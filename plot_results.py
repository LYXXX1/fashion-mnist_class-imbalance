"""从正式预测与评分表生成均值、样本标准差、配对差值和报告图表。"""
import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from evaluate import write_rows
from prepare_data import CONFIG, DATA, ROOT, load_idx
from font_config import configure_chinese_font

METHODS = dict(baseline_ce='普通交叉熵', oversampling='平衡重采样',
               weighted_ce='类别加权交叉熵', focal_loss='Focal Loss')
CONDITIONS = tuple(CONFIG['conditions'])
SEEDS = CONFIG['training_seeds']
SPLITS = ('test_full', 'test_IR5_aux')
SCORES = ('accuracy', 'macro_f1', 'balanced_accuracy', 'minority_mean_recall', 'majority_mean_recall')
CLASSES = ('T恤', '裤子', '套头衫', '连衣裙', '外套', '凉鞋', '衬衫', '运动鞋', '包', '短靴')
COLORS = ('#ba6248', '#137f79', '#355596', '#826098')


def configure_fonts():
    configure_chinese_font()
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titleweight': 'bold', 'axes.unicode_minus': False})

def save(figures, fig, name):
    fig.savefig(figures / f'{name}.png', dpi=190, bbox_inches='tight', pad_inches=0.16)
    plt.close(fig)


def load_scores(path):
    with (path / 'scores.csv').open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    by_key = {(r['test_split'], r['condition'], r['strategy'], int(r['seed'])): r for r in rows}
    expected = {(split, ir, method, seed) for split in SPLITS for ir in CONDITIONS
                for method in METHODS for seed in SEEDS}
    if by_key.keys() != expected or len(rows) != len(expected):
        raise ValueError('正式结果存在缺行或重复行')
    return by_key


def summarize(path, scores):
    aggregate = []
    paired = []
    metrics = (*SCORES, *(f'recall_class_{i}' for i in range(10)), 'runtime_sec', 'val_macro_f1')
    for split in SPLITS:
        for ir in CONDITIONS:
            for method in METHODS:
                records = [scores[split, ir, method, seed] for seed in SEEDS]
                base = [scores[split, ir, 'baseline_ce', seed] for seed in SEEDS]
                row = {'test_split': split, 'condition': ir, 'strategy': method, 'n_seeds': len(SEEDS)}
                diff = dict(row)
                for metric in metrics:
                    values = [float(r[metric]) for r in records]
                    row[f'{metric}_mean'], row[f'{metric}_sd'] = mean(values), stdev(values)
                    if metric in SCORES:
                        differences = [value - float(r[metric]) for value, r in zip(values, base)]
                        diff[f'{metric}_delta_mean'], diff[f'{metric}_delta_sd'] = mean(differences), stdev(differences)
                aggregate.append(row)
                paired.append(diff)
    write_rows(path / 'summary.csv', aggregate)
    write_rows(path / 'paired_deltas_vs_baseline.csv', paired)
    return {(r['test_split'], r['condition'], r['strategy']): r for r in aggregate}


def trends(figures, summary):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.55), layout='constrained')
    fig.suptitle('不同训练策略在各不平衡比例下的测试集表现', fontsize=13, fontweight='bold')
    titles = {'accuracy': '准确率', 'macro_f1': 'Macro-F1', 'minority_mean_recall': '少数类平均召回率'}
    for ax, (metric, title) in zip(axes, titles.items()):
        for offset, (method, color, marker) in enumerate(zip(METHODS, COLORS, ('o', 's', '^', 'D'))):
            cells = [summary['test_full', ir, method] for ir in CONDITIONS]
            ax.errorbar(np.arange(3) + (offset - 1.5) * .036, [r[f'{metric}_mean'] for r in cells],
                        yerr=[r[f'{metric}_sd'] for r in cells], marker=marker, color=color, capsize=3,
                        markersize=4.5, label=METHODS[method])
        ax.set(xticks=range(3), xticklabels=['1:1', '5:1', '10:1'], xlabel='训练集不平衡比',
               title=title, ylim=(.52, .87))
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.grid(axis='y', alpha=.25)
    handles, labels = axes[0].get_legend_handles_labels()
    legend = fig.legend(handles, labels, ncol=4, loc='outside lower center', frameon=False)
    legend.set_title('官方完整测试集  /  三种子均值 ± 样本标准差')
    save(figures, fig, 'metric_trends')


def minority_recall(figures, summary):
    fig, ax = plt.subplots(figsize=(8.7, 3.6), layout='constrained')
    ax.set_xlabel('少数类类别')
    idx = CONFIG['minority_classes']
    ax.set_title('IR10条件下四种训练策略的少数类召回率对比', fontsize=12, fontweight='bold')
    positions = np.arange(len(idx))
    for i, (method, color) in enumerate(zip(METHODS, COLORS)):
        cell = summary['test_full', 'IR10', method]
        ys = [cell[f'recall_class_{j}_mean'] for j in idx]
        sd = [cell[f'recall_class_{j}_sd'] for j in idx]
        ax.bar(positions + (i - 1.5) * .18, ys, .17, yerr=sd, color=color,
               capsize=2, label=METHODS[method], error_kw={'elinewidth': 1})
    ax.set(xticks=positions, xticklabels=[CLASSES[j] for j in idx], ylim=(0, 1.04), ylabel='召回率')
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.grid(axis='y', alpha=.22)
    ax.legend(ncol=4, frameon=False, loc='upper center', bbox_to_anchor=(.5, -.11))
    save(figures, fig, 'minority_recall_ir10')


def prior_fig(figures, summary):
    subset = 'test_IR5_aux'
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3), layout='constrained')
    fig.suptitle('IR10训练条件下：Accuracy与Macro-F1评价差异', fontsize=12, fontweight='bold')
    for ax, metric, title in zip(axes, ('accuracy', 'macro_f1'), ('准确率', 'Macro-F1')):
        for y, (method, color) in enumerate(zip(('baseline_ce', 'oversampling'), COLORS)):
            cell = summary[subset, 'IR10', method]
            ax.errorbar(cell[f'{metric}_mean'], y, xerr=cell[f'{metric}_sd'], fmt='o', color=color, capsize=5)
        ax.set(title=title, yticks=[0, 1], yticklabels=['普通交叉熵', '平衡重采样'], ylim=(-.55, 1.55),
               xlim=(.76, .905), xlabel='测试得分')
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.grid(axis='x', alpha=.25)
    save(figures, fig, 'metric_reversal')


def confusions(path, figures):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.18), layout='constrained')
    fig.suptitle('IR10条件下不同训练策略的混淆矩阵', fontsize=12, fontweight='bold')
    with np.load(path / 'confusion_matrices.npz') as values:
        for ax, method in zip(axes, ('baseline_ce', 'weighted_ce')):
            matrix = sum(values[f'IR10_{method}_s{seed}_test_full'] for seed in SEEDS)
            rows = matrix / matrix.sum(axis=1, keepdims=True)
            im = ax.imshow(rows, cmap='Blues', vmin=0, vmax=1)
            ax.set(xticks=range(10), xticklabels=CLASSES, yticks=range(10), yticklabels=CLASSES,
                   xlabel='预测类别', ylabel='真实类别', title=METHODS[method])
            ax.tick_params(axis='x', labelrotation=45)
            for i, j in zip(*np.where(rows >= .07)):
                ax.text(j, i, f'{100 * rows[i, j]:.0f}', ha='center', va='center', fontsize=8.5,
                        color='white' if rows[i, j] >= .48 else '#22344e')
        bar = fig.colorbar(im, ax=axes, shrink=.76, format=PercentFormatter(1, 0))
        bar.ax.set_ylabel('同一真实类别的占比')
    save(figures, fig, 'confusion_ir10')


def examples(path, figures):
    test = load_idx(DATA / 't10k-images-idx3-ubyte.gz', (10000, 28, 28))
    with np.load(path / 'predictions.npz') as data:
        labels = data['labels']
        base, weighted = [data[f'IR10_{method}_s42'] for method in ('baseline_ce', 'weighted_ce')]
    conditions = [(labels == 6) & (base == 4) & (weighted == 6),
                  (labels == 6) & (base == 4) & (weighted == 4),
                  (labels == 4) & (base == 4) & (weighted == 6)]
    selected = [int(np.flatnonzero(group)[0]) for group in conditions]
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.4), layout='constrained')
    fig.suptitle('IR10基线与类别加权策略的误分类样本对照', fontsize=12, fontweight='bold')
    evidence = []
    for ax, i in zip(axes, selected):
        ax.imshow(test[i], cmap='gray', vmin=0, vmax=255, interpolation='nearest')
        ax.set_title(f'真实{CLASSES[labels[i]]}  /  索引 {i}', fontsize=11)
        ax.set_xlabel(f'基线 {CLASSES[base[i]]}   ·   加权 {CLASSES[weighted[i]]}')
        ax.set_xticks([])
        ax.set_yticks([])
        evidence.append({'test_index': i, 'true_class': int(labels[i]),
                         'baseline_prediction': int(base[i]), 'weighted_prediction': int(weighted[i]),
                         'condition': 'IR10', 'seed': 42})
    save(figures, fig, 'error_examples')
    write_rows(path / 'error_cases.csv', evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'results' / 'formal')
    args = parser.parse_args()
    figures = args.out / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    configure_fonts()
    summary = summarize(args.out, load_scores(args.out))
    trends(figures, summary)
    minority_recall(figures, summary)
    prior_fig(figures, summary)
    confusions(args.out, figures)
    examples(args.out, figures)


if __name__ == '__main__':
    main()
