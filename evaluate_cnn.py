"""使用冻结CNN检查点评估官方完整测试集与固定IR5辅助测试子集。"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from cnn_model import SmallCNN
from evaluate import metrics, write_rows
from prepare_data import CONFIG, DATA, ROOT, load_idx
from train_cnn import predict, read_plan


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',type=Path,default=ROOT/'results'/'cnn'); a=p.parse_args()
    plan=read_plan(); records=[]
    for row in plan:
        m=a.out/'metadata'/f"{row['run_id']}.json"; c=a.out/'checkpoints'/f"{row['run_id']}.pt"
        if not m.exists() or not c.exists(): raise SystemExit(f"缺少训练结果：{row['run_id']}，请先完成 train_cnn.py")
        records.append(json.loads(m.read_text(encoding='utf-8')))
    x=load_idx(DATA/'t10k-images-idx3-ubyte.gz',(10000,28,28)).astype(np.float32).reshape(-1,784)/255
    y=load_idx(DATA/'t10k-labels-idx1-ubyte.gz',(10000,))
    with np.load(ROOT/'results'/'split_indices.npz') as z: subsets={k:z[k] for k in ('test_full','test_IR5_aux')}
    rows=[]; predictions={}; matrices={}
    for row,rec in zip(plan,records):
        model=SmallCNN()
        try: state=torch.load(a.out/'checkpoints'/f"{row['run_id']}.pt",map_location='cpu',weights_only=True)
        except TypeError: state=torch.load(a.out/'checkpoints'/f"{row['run_id']}.pt",map_location='cpu')
        model.load_state_dict(state); pred=predict(model,x); predictions[row['run_id']]=pred.astype('uint8')
        for split,idx in subsets.items():
            scores,matrix=metrics(y[idx],pred[idx]); matrices[f"{row['run_id']}_{split}"]=matrix
            rows.append({**{k:row[k] for k in ('run_id','condition','strategy','seed','total_samples')},'architecture':'CNN', 'test_split':split,'test_n':len(idx),'best_epoch':rec['best_epoch'],'val_macro_f1':rec['val_macro_f1'],'runtime_sec':rec['runtime_sec'],**scores})
    write_rows(a.out/'scores.csv',rows)
    np.savez_compressed(a.out/'predictions.npz',**predictions,labels=y)
    np.savez_compressed(a.out/'confusion_matrices.npz',**matrices)
    print(f'{len(records)} CNN模型，{len(rows)}条测试评分已保存到 {a.out}')
if __name__=='__main__': main()
