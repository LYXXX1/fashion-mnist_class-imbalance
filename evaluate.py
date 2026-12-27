"""使用已选定的检查点，在冻结的官方测试集上汇总真实预测。"""
import argparse
import csv
from pathlib import Path

import numpy as np

from model import MLP
from prepare_data import CONFIG, DATA, ROOT, load_idx

MAJORITY = CONFIG['majority_classes']
MINORITY = CONFIG['minority_classes']


def predict(model, images, batch_size=512):
    return np.concatenate([
        model.forward(images[i:i + batch_size])[0].argmax(axis=1)
        for i in range(0, len(images), batch_size)
    ])


def metrics(labels, prediction):
    matrix = np.bincount(10 * labels.astype('int64') + prediction, minlength=100).reshape(10, 10)
    true_positive = matrix.diagonal()
    support = matrix.sum(axis=1)
    recall = true_positive / support
    f1 = 2 * true_positive / (support + matrix.sum(axis=0))
    return {
        'accuracy': float(true_positive.sum() / matrix.sum()),
        'macro_f1': float(f1.mean()),
        'balanced_accuracy': float(recall.mean()),
        'majority_mean_recall': float(recall[MAJORITY].mean()),
        'minority_mean_recall': float(recall[MINORITY].mean()),
        **{f'recall_class_{c}': float(value) for c, value in enumerate(recall)}
    }, matrix


def write_rows(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'results' / 'formal')
    args = parser.parse_args()
    from train import metadata, read_plan

    plan = read_plan()
    records = [metadata(args.out, row) for row in plan]
    if not all(records):
        raise SystemExit('请先完成所有正式训练。无需用测试集检查调参或试跑。')

    test_raw = load_idx(DATA / 't10k-images-idx3-ubyte.gz', (10000, 28, 28))
    images = test_raw.reshape(-1, 784).astype('float32') / 255
    labels = load_idx(DATA / 't10k-labels-idx1-ubyte.gz', (10000,))
    with np.load(ROOT / 'results' / 'split_indices.npz') as data:
        subsets = {key: data[key] for key in ('test_full', 'test_IR5_aux')}

    rows = []
    predictions, matrices = {}, {}
    for row, record in zip(plan, records):
        run_id = row['run_id']
        model = MLP(int(row['seed']))
        with np.load(args.out / 'checkpoints' / f'{run_id}.npz') as checkpoint:
            model.params = [checkpoint[f'arr_{i}'] for i in range(6)]
        prediction = predict(model, images)
        predictions[run_id] = prediction.astype('uint8')
        for name, idx in subsets.items():
            scores, matrix = metrics(labels[idx], prediction[idx])
            matrices[f'{run_id}_{name}'] = matrix
            rows.append({
                **{key: row[key] for key in ('run_id', 'condition', 'strategy', 'seed', 'total_samples')},
                'test_split': name, 'test_n': len(idx),
                'best_epoch': record['best_epoch'], 'val_macro_f1': record['val_macro_f1'],
                'runtime_sec': record['runtime_sec'], **scores,
            })
    write_rows(args.out / 'scores.csv', rows)
    np.savez_compressed(args.out / 'predictions.npz', **predictions, labels=labels)
    np.savez_compressed(args.out / 'confusion_matrices.npz', **matrices)
    print(f'{len(records)} models, {len(rows)} metric rows saved to {args.out}')


if __name__ == '__main__':
    main()
