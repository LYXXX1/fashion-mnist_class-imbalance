"""运行冻结的 Fashion-MNIST 因素实验，训练及选模仅读取官方训练文件。"""
import argparse
import csv
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np

from evaluate import metrics, predict, write_rows
from model import Adam, MLP, loss_gradient
from prepare_data import CONFIG, DATA, OFFICIAL_MD5, ROOT, load_idx

SETTINGS = CONFIG['training_settings']


def read_plan():
    with (ROOT / 'run_plan.csv').open(newline='', encoding='utf-8-sig') as source:
        return list(csv.DictReader(source))


def split_digest():
    return hashlib.sha256((ROOT / 'results' / 'split_indices.npz').read_bytes()).hexdigest()


def provenance(row):
    code_hash = hashlib.sha256()
    for filename in ('train.py', 'evaluate.py', 'model.py'):
        code_hash.update((ROOT / filename).read_bytes())
    return {
        'configuration': SETTINGS,
        'code_sha256': code_hash.hexdigest(),
        'split_sha256': split_digest(),
        'condition': row['condition'],
        'strategy': row['strategy'],
        'seed': int(row['seed']),
        'numpy': np.__version__,
        'python': platform.python_version(),
        'platform': platform.platform(),
    }


def metadata(out, row):
    key = row['run_id']
    if (out / 'metadata' / f'{key}.json').is_file() and all(
        (out / subfolder / f'{key}.{extension}').is_file()
        for subfolder, extension in [('checkpoints', 'npz'), ('history', 'csv')]
    ):
        record = json.loads((out / 'metadata' / f'{key}.json').read_text(encoding='utf-8'))
        if any(record[k] != v for k, v in provenance(row).items()):
            raise ValueError(f'{key}: 已有记录对应其他代码、配置、划分或环境，请使用新的 --out 目录。')
        return record
    return None


def epoch_order(labels, by_class, strategy, rng):
    quota = len(labels) // len(by_class)
    if strategy != 'oversampling' or all(len(indices) == quota for indices in by_class):
        return rng.permutation(len(labels))
    parts = []
    for indices in by_class:
        shuffled = rng.permutation(indices)
        if len(indices) < quota:
            extra = rng.choice(indices, size=quota - len(indices), replace=True)
            shuffled = np.concatenate((shuffled, extra))
        parts.append(shuffled[:quota])
    return rng.permutation(np.concatenate(parts))


def fit(row, train_images, labels, val_x, val_y, out, epochs, formal):
    seed = int(row['seed'])
    strategy = row['strategy']
    model = MLP(seed)
    optimizer = Adam(model.params, SETTINGS['learning_rate'])
    rng = np.random.default_rng(seed)
    batch = SETTINGS['batch_size']
    by_class = [np.flatnonzero(labels == c) for c in range(10)]
    weights = np.float32(len(labels) / (10 * np.array([len(part) for part in by_class])))
    best, best_epoch, params = -np.inf, None, None
    history = []
    start = perf_counter()
    for epoch in range(1, epochs + 1):
        order = epoch_order(labels, by_class, strategy, rng)
        total_loss = 0.0
        for start_idx in range(0, len(order), batch):
            idx = order[start_idx:start_idx + batch]
            logits, activations = model.forward(train_images[idx])
            loss, delta = loss_gradient(logits, labels[idx], strategy, weights, SETTINGS['focal_gamma'])
            optimizer.update(model.backward(delta, activations))
            total_loss += loss * len(idx)
        scores, _ = metrics(val_y, predict(model, val_x))
        val_f1 = scores['macro_f1']
        history.append({'epoch': epoch, 'train_loss': total_loss / len(order), 'val_macro_f1': val_f1,
                        'val_accuracy': scores['accuracy']})
        if val_f1 > best:
            best, best_epoch = val_f1, epoch
            params = [param.copy() for param in model.params]
    run_id = row['run_id']
    elapsed = round(perf_counter() - start, 3)
    print(f'{run_id}  val Macro-F1={best:.4f}  epoch={best_epoch}  {elapsed:.2f}s', flush=True)
    if formal:
        np.savez_compressed(out / 'checkpoints' / f'{run_id}.npz', *params)
        write_rows(out / 'history' / f'{run_id}.csv', history)
        record = {**provenance(row), 'best_epoch': best_epoch, 'val_macro_f1': best, 'runtime_sec': elapsed}
        path = out / 'metadata' / f'{run_id}.json'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding='utf-8')
        temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true', help='只试跑 IR1 基线一轮，无正式输出')
    parser.add_argument('--run-id', help='只运行这条正式配置，供分批训练')
    parser.add_argument('--out', type=Path, default=ROOT / 'results' / 'formal')
    args = parser.parse_args()
    if args.smoke and args.run_id:
        parser.error('--smoke 与 --run-id 只能使用一个')
    for name in ('train-images-idx3-ubyte.gz', 'train-labels-idx1-ubyte.gz'):
        if hashlib.md5((DATA / name).read_bytes()).hexdigest() != OFFICIAL_MD5[name]:
            raise ValueError(f'官方原件校验失败：{name}')
    train_raw = load_idx(DATA / 'train-images-idx3-ubyte.gz', (60000, 28, 28))
    labels = load_idx(DATA / 'train-labels-idx1-ubyte.gz', (60000,))
    with np.load(ROOT / 'results' / 'split_indices.npz') as data:
        splits = {key: data[key] for key in ('val', 'train_IR1', 'train_IR5', 'train_IR10')}
    expected_hash = json.loads((ROOT / 'results' / 'verification.json').read_text())['split_indices_sha256']
    if split_digest() != expected_hash:
        raise ValueError('索引文件校验失败')
    val_idx = splits['val']
    val_x = train_raw[val_idx].reshape(-1, 784).astype('float32') / 255
    plan = read_plan()
    if args.smoke:
        plan = plan[:1]
    if args.run_id:
        plan = [row for row in plan if row['run_id'] == args.run_id]
        if not plan:
            parser.error('未找到该 run-id')
    if not args.smoke:
        for name in ('checkpoints', 'history', 'metadata'):
            (args.out / name).mkdir(parents=True, exist_ok=True)
    cached = {}
    for row in plan:
        if not args.smoke and metadata(args.out, row):
            print(f"{row['run_id']}  已完成", flush=True)
            continue
        name = row['condition']
        if name not in cached:
            idx = splits[f'train_{name}']
            cached[name] = (train_raw[idx].reshape(-1, 784).astype('float32') / 255, labels[idx])
        train_x, train_y = cached[name]
        epochs = 1 if args.smoke else SETTINGS['epochs']
        fit(row, train_x, train_y, val_x, labels[val_idx], args.out, epochs, not args.smoke)


if __name__ == '__main__':
    main()
