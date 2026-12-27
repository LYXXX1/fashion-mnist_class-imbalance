"""使用与 MLP 相同的数据划分、条件、策略、种子和选模协议训练 CNN。"""
import argparse, csv, hashlib, json, os, platform, random, sys
from pathlib import Path
from time import perf_counter

for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
import torch
from cnn_model import SmallCNN, parameter_count
from evaluate import metrics, write_rows
from prepare_data import CONFIG, DATA, OFFICIAL_MD5, ROOT, load_idx

SETTINGS = CONFIG['training_settings']
DEVICE = torch.device('cpu')
torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def read_plan():
    with (ROOT / 'run_plan.csv').open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def split_digest():
    return hashlib.sha256((ROOT / 'results' / 'split_indices.npz').read_bytes()).hexdigest()


def code_digest():
    h = hashlib.sha256()
    for name in ('train_cnn.py', 'cnn_model.py', 'evaluate.py', 'prepare_data.py'):
        h.update((ROOT / name).read_bytes())
    return h.hexdigest()


def provenance(row):
    return {
        'architecture': 'SmallCNN-Conv(1,16)-Pool-Conv(16,32)-Pool-FC(1568,64,10)',
        'configuration': SETTINGS,
        'code_sha256': code_digest(),
        'split_sha256': split_digest(),
        'condition': row['condition'], 'strategy': row['strategy'], 'seed': int(row['seed']),
        'torch': torch.__version__, 'numpy': np.__version__, 'python': platform.python_version(),
        'device': 'CPU', 'parameter_count': 105866,
    }


def cached_record(out, row):
    key = row['run_id']
    paths = [out/'checkpoints'/f'{key}.pt', out/'history'/f'{key}.csv', out/'metadata'/f'{key}.json']
    if all(p.is_file() for p in paths):
        rec = json.loads(paths[2].read_text(encoding='utf-8'))
        if any(rec.get(k) != v for k, v in provenance(row).items()):
            raise ValueError(f'{key}: 已有CNN结果与当前代码/配置/数据/环境不匹配，请更换 --out。')
        return rec
    return None


def epoch_order(labels, by_class, strategy, rng):
    quota = len(labels) // len(by_class)
    if strategy != 'oversampling' or all(len(x) == quota for x in by_class):
        return rng.permutation(len(labels))
    parts = []
    for indices in by_class:
        shuffled = rng.permutation(indices)
        if len(indices) < quota:
            extra = rng.choice(indices, size=quota-len(indices), replace=True)
            shuffled = np.concatenate((shuffled, extra))
        parts.append(shuffled[:quota])
    return rng.permutation(np.concatenate(parts))


def loss_for(logits, y, strategy, weights, gamma):
    ce = torch.nn.functional.cross_entropy(logits, y, reduction='none')
    if strategy == 'weighted_ce':
        return (ce * weights[y]).mean()
    if strategy == 'focal_loss':
        pt = torch.exp(-ce)
        return (((1.0 - pt) ** gamma) * ce).mean()
    return ce.mean()


def tensor_images(images):
    return torch.from_numpy(images.reshape(-1,1,28,28).astype(np.float32))


def predict(model, images, batch_size=512):
    model.eval(); out=[]
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            x = tensor_images(images[i:i+batch_size]).to(DEVICE)
            out.append(model(x).argmax(1).cpu().numpy())
    return np.concatenate(out)


def fit(row, train_images, labels, val_x, val_y, out, epochs, formal):
    seed=int(row['seed'])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    model=SmallCNN().to(DEVICE)
    optimizer=torch.optim.Adam(model.parameters(), lr=SETTINGS['learning_rate'])
    rng=np.random.default_rng(seed)
    by_class=[np.flatnonzero(labels==c) for c in range(10)]
    weights=torch.tensor(len(labels)/(10*np.array([len(x) for x in by_class])), dtype=torch.float32, device=DEVICE)
    X=tensor_images(train_images); Y=torch.from_numpy(labels.astype(np.int64))
    VX=tensor_images(val_x); VY=val_y.astype(np.int64)
    best=-float('inf'); best_epoch=None; best_state=None; history=[]
    batch=int(SETTINGS['batch_size']); start=perf_counter()
    for epoch in range(1, epochs+1):
        model.train(); order=epoch_order(labels, by_class, row['strategy'], rng); total_loss=0.0
        for st in range(0,len(order),batch):
            idx=order[st:st+batch]
            xb=X[idx].to(DEVICE); yb=Y[idx].to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            logits=model(xb)
            loss=loss_for(logits,yb,row['strategy'],weights,float(SETTINGS['focal_gamma']))
            loss.backward(); optimizer.step()
            total_loss += float(loss.detach())*len(idx)
        pred=predict(model,val_x)
        scores,_=metrics(VY,pred); vf1=scores['macro_f1']
        history.append({'epoch':epoch,'train_loss':total_loss/len(order),'val_macro_f1':vf1,'val_accuracy':scores['accuracy']})
        if vf1>best:
            best=vf1; best_epoch=epoch
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    elapsed=round(perf_counter()-start,3)
    print(f"CNN {row['run_id']} val_MacroF1={best:.4f} epoch={best_epoch} time={elapsed:.1f}s",flush=True)
    if formal:
        torch.save(best_state,out/'checkpoints'/f"{row['run_id']}.pt")
        write_rows(out/'history'/f"{row['run_id']}.csv",history)
        rec={**provenance(row),'best_epoch':best_epoch,'val_macro_f1':best,'runtime_sec':elapsed}
        (out/'metadata'/f"{row['run_id']}.json").write_text(json.dumps(rec,indent=2,ensure_ascii=False),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true',help='只跑第一组1个epoch，不写正式结果')
    parser.add_argument('--run-id',help='只训练指定 run_id')
    parser.add_argument('--out',type=Path,default=ROOT/'results'/'cnn')
    args=parser.parse_args()
    if args.smoke and args.run_id: parser.error('--smoke 与 --run-id 不能同时使用')
    for name in ('train-images-idx3-ubyte.gz','train-labels-idx1-ubyte.gz'):
        if hashlib.md5((DATA/name).read_bytes()).hexdigest()!=OFFICIAL_MD5[name]: raise ValueError(f'官方原件校验失败：{name}')
    raw=load_idx(DATA/'train-images-idx3-ubyte.gz',(60000,28,28)); labels_all=load_idx(DATA/'train-labels-idx1-ubyte.gz',(60000,))
    with np.load(ROOT/'results'/'split_indices.npz') as z:
        splits={k:z[k] for k in ('val','train_IR1','train_IR5','train_IR10')}
    expected=json.loads((ROOT/'results'/'verification.json').read_text())['split_indices_sha256']
    if split_digest()!=expected: raise ValueError('冻结数据划分摘要不匹配')
    val_idx=splits['val']; val_x=raw[val_idx].astype(np.float32)/255; val_y=labels_all[val_idx]
    plan=read_plan()
    if args.smoke: plan=plan[:1]
    if args.run_id:
        plan=[r for r in plan if r['run_id']==args.run_id]
        if not plan: parser.error('run_id不存在')
    if not args.smoke:
        for d in ('checkpoints','history','metadata'): (args.out/d).mkdir(parents=True,exist_ok=True)
    cache={}
    for row in plan:
        if not args.smoke and cached_record(args.out,row):
            print('CNN',row['run_id'],'已完成，跳过',flush=True); continue
        cond=row['condition']
        if cond not in cache:
            idx=splits['train_'+cond]; cache[cond]=(raw[idx].astype(np.float32)/255,labels_all[idx])
        fit(row,*cache[cond],val_x,val_y,args.out,1 if args.smoke else int(SETTINGS['epochs']),not args.smoke)

if __name__=='__main__': main()
