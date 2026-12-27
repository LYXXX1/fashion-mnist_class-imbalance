"""核验独立复现目录中的检查点、训练历史、预测与评分是否相互一致。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from evaluate import metrics
from train import metadata, read_plan
from prepare_data import CONFIG, ROOT


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results/reproduction'))
    parser.add_argument('--archive', type=Path, default=Path('results/formal'))
    args = parser.parse_args()
    out = args.out
    plan = read_plan()
    errors, warnings = [], []

    # 1. 检查36份训练产物及其来源信息。
    for row in plan:
        run_id = row['run_id']
        cp = out / 'checkpoints' / f'{run_id}.npz'
        hist = out / 'history' / f'{run_id}.csv'
        meta = out / 'metadata' / f'{run_id}.json'
        if not (cp.is_file() and hist.is_file() and meta.is_file()):
            errors.append(f'{run_id}: 缺少 checkpoint/history/metadata')
            continue
        try:
            record = metadata(out, row)
            if record is None:
                errors.append(f'{run_id}: 元数据与当前代码、配置或划分不匹配')
                continue
            history = read_csv(hist)
            if len(history) != CONFIG['training_settings']['epochs']:
                errors.append(f'{run_id}: 训练历史轮数不是预设轮数')
            vals = [float(r['val_macro_f1']) for r in history]
            best_epoch = int(np.argmax(vals)) + 1
            if best_epoch != int(record['best_epoch']):
                errors.append(f'{run_id}: metadata最佳轮次与history不一致')
            with np.load(cp) as z:
                params = [z[f'arr_{i}'] for i in range(6)]
            expected_shapes = [(784, 64), (64,), (64, 32), (32,), (32, 10), (10,)]
            if [p.shape for p in params] != expected_shapes:
                errors.append(f'{run_id}: checkpoint参数形状异常')
        except Exception as exc:
            errors.append(f'{run_id}: 检查失败：{exc}')

    # 2. 检查72行评分能否从保存的预测逐项复算。
    scores_path = out / 'scores.csv'
    pred_path = out / 'predictions.npz'
    if not scores_path.is_file() or not pred_path.is_file():
        errors.append('缺少 scores.csv 或 predictions.npz')
    else:
        score_rows = read_csv(scores_path)
        expected_n = len(plan) * 2
        if len(score_rows) != expected_n:
            errors.append(f'scores.csv应有{expected_n}行，实际{len(score_rows)}行')
        with np.load(pred_path) as pred:
            if 'labels' not in pred.files:
                errors.append('predictions.npz缺少labels')
            else:
                labels = pred['labels']
                if len(labels) != 10000:
                    errors.append('预测标签长度不是10000')
                subset = np.load(ROOT / 'results' / 'split_indices.npz')['test_IR5_aux']
                expected_splits = {'test_full': np.arange(10000), 'test_IR5_aux': subset}
                for row in score_rows:
                    rid, split = row['run_id'], row['test_split']
                    if rid not in pred.files or split not in expected_splits:
                        errors.append(f'{rid}/{split}: 预测或测试划分不存在')
                        continue
                    idx = expected_splits[split]
                    actual, _ = metrics(labels[idx], pred[rid][idx])
                    for key, value in actual.items():
                        if key not in row or not np.isclose(float(row[key]), value, atol=1e-12, rtol=0):
                            errors.append(f'{rid}/{split}: {key}无法由预测复算')
                            break

    # 3. 与随包旧结果比较；差异只告警，不把旧文件覆盖或伪装成一致。
    comparison = {'archived_scores_present': False, 'different_rows': None,
                  'max_abs_accuracy_difference': None}
    old_scores = args.archive / 'scores.csv'
    if old_scores.is_file() and scores_path.is_file():
        old = {(r['run_id'], r['test_split']): r for r in read_csv(old_scores)}
        new = {(r['run_id'], r['test_split']): r for r in read_csv(scores_path)}
        common = old.keys() & new.keys()
        changed = [k for k in common if not np.isclose(float(old[k]['accuracy']),
                                                        float(new[k]['accuracy']), atol=1e-12)]
        diffs = [abs(float(old[k]['accuracy']) - float(new[k]['accuracy'])) for k in common]
        comparison = {'archived_scores_present': True, 'common_rows': len(common),
                      'different_accuracy_rows': len(changed),
                      'max_abs_accuracy_difference': max(diffs) if diffs else 0.0}
        if changed:
            warnings.append(f'旧版results/formal与本次results/reproduction有{len(changed)}行Accuracy不同；请勿混用旧报告数值与新预测。')

    result = {
        'reproduction_directory': str(out),
        'planned_runs': len(plan),
        'checkpoint_count': len(list((out / 'checkpoints').glob('*.npz'))) if (out / 'checkpoints').exists() else 0,
        'history_count': len(list((out / 'history').glob('*.csv'))) if (out / 'history').exists() else 0,
        'metadata_count': len(list((out / 'metadata').glob('*.json'))) if (out / 'metadata').exists() else 0,
        'errors': errors, 'warnings': warnings, 'archived_comparison': comparison,
        'reproduction_integrity_passed': not errors,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / 'verification_report.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
