"""合并MLP/CNN测试结果，计算均值、样本标准差和架构对照图。"""
import argparse, csv
from pathlib import Path
from statistics import mean, stdev
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from font_config import configure_chinese_font
configure_chinese_font()
from evaluate import write_rows
from prepare_data import ROOT

METRICS=['accuracy','macro_f1','balanced_accuracy','minority_mean_recall','majority_mean_recall']
STRATEGY_LABELS={'baseline_ce':'普通交叉熵','oversampling':'过采样','weighted_ce':'类别加权交叉熵','focal_loss':'Focal Loss'}

def read(path):
    with path.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def main():
    p=argparse.ArgumentParser();p.add_argument('--mlp',type=Path,default=ROOT/'results'/'reproduction');p.add_argument('--cnn',type=Path,default=ROOT/'results'/'cnn');p.add_argument('--out',type=Path,default=ROOT/'results'/'architecture_comparison');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    mlp=read(a.mlp/'scores.csv');cnn=read(a.cnn/'scores.csv')
    if len(mlp)!=72 or len(cnn)!=72: raise SystemExit(f'评分行数不完整：MLP={len(mlp)}, CNN={len(cnn)}，每种架构应72行。')
    rows=[]
    for arch,data in [('MLP',mlp),('CNN',cnn)]:
        for r in data: rows.append({'architecture':arch,**r})
    write_rows(a.out/'all_scores.csv',rows)
    summary=[]
    for arch,data in [('MLP',mlp),('CNN',cnn)]:
      for split in ('test_full','test_IR5_aux'):
       for cond in ('IR1','IR5','IR10'):
        for strategy in ('baseline_ce','oversampling','weighted_ce','focal_loss'):
         group=[r for r in data if r['test_split']==split and r['condition']==cond and r['strategy']==strategy]
         if len(group)!=3: raise SystemExit(f'分组种子数量错误 {arch}/{split}/{cond}/{strategy}: {len(group)}')
         out={'architecture':arch,'test_split':split,'condition':cond,'strategy':strategy,'n_seeds':3}
         for m in METRICS:
          vals=[float(r[m]) for r in group];out[m+'_mean']=mean(vals);out[m+'_sd']=stdev(vals)
         out['runtime_sec_mean']=mean(float(r['runtime_sec']) for r in group)
         summary.append(out)
    write_rows(a.out/'summary_mean_sd.csv',summary)
    # paired architecture differences, matching condition/strategy/seed and test split
    idx={(r['architecture'],r['test_split'],r['condition'],r['strategy'],r['seed']):r for r in rows}
    paired=[]
    for split in ('test_full','test_IR5_aux'):
      for cond in ('IR1','IR5','IR10'):
       for strategy in ('baseline_ce','oversampling','weighted_ce','focal_loss'):
        for seed in ('42','123','2026'):
         m=idx[('MLP',split,cond,strategy,seed)];c=idx[('CNN',split,cond,strategy,seed)]
         r={'test_split':split,'condition':cond,'strategy':strategy,'seed':seed}
         for metric in METRICS:r['CNN_minus_MLP_'+metric]=float(c[metric])-float(m[metric])
         paired.append(r)
    write_rows(a.out/'paired_CNN_minus_MLP.csv',paired)
    # Plot Macro-F1 and minority recall by IR, separate architecture/strategy lines.
    colors={'MLP':'#2563eb','CNN':'#dc2626'}
    for metric,title,filename in [('macro_f1','Macro-F1','macro_f1_by_IR.png'),('minority_mean_recall','少数类平均召回率','minority_recall_by_IR.png')]:
      fig,axs=plt.subplots(1,2,figsize=(12,4.8),sharey=True)
      for ax,split in zip(axs,('test_full','test_IR5_aux')):
       for arch in ('MLP','CNN'):
        for strategy,ls in zip(('baseline_ce','oversampling','weighted_ce','focal_loss'),('-','--','-.',':')):
         sub=[r for r in summary if r['architecture']==arch and r['test_split']==split and r['strategy']==strategy]
         sub=sorted(sub,key=lambda r:int(r['condition'][2:]))
         ax.errorbar([1,5,10],[r[metric+'_mean'] for r in sub],yerr=[r[metric+'_sd'] for r in sub],marker='o',linestyle=ls,color=colors[arch],alpha=.85,label=f'{arch}—{STRATEGY_LABELS[strategy]}')
       ax.set_title('官方完整测试集' if split=='test_full' else '固定IR5辅助测试子集');ax.set_xlabel('训练集不平衡比例（IR）');ax.set_xticks([1,5,10]);ax.set_ylabel('Macro-F1' if metric=='macro_f1' else '少数类平均召回率');ax.grid(alpha=.25)
      axs[1].legend(fontsize=7,ncol=2,bbox_to_anchor=(1.02,1),loc='upper left');fig.suptitle(f'{title}：MLP与CNN对照（均值±样本标准差）');fig.tight_layout();fig.savefig(a.out/filename,dpi=180,bbox_inches='tight');plt.close(fig)
    # Heatmap of paired CNN-MLP Macro-F1 differences averaged over seeds.
    strategies=['baseline_ce','oversampling','weighted_ce','focal_loss']
    conditions=['IR1','IR5','IR10']
    delta=np.zeros((len(conditions),len(strategies)))
    for i,cond in enumerate(conditions):
      for j,strategy in enumerate(strategies):
        vals=[float(r['CNN_minus_MLP_macro_f1']) for r in paired if r['test_split']=='test_full' and r['condition']==cond and r['strategy']==strategy]
        delta[i,j]=np.mean(vals)
    fig,ax=plt.subplots(figsize=(8,4.2));lim=max(abs(delta.min()),abs(delta.max()))
    im=ax.imshow(delta,cmap='RdBu_r',vmin=-lim,vmax=lim,aspect='auto')
    ax.set_xticks(range(4),['普通交叉熵','过采样','类别加权交叉熵','Focal Loss'])
    ax.set_yticks(range(3),conditions);ax.set_xlabel('训练策略');ax.set_ylabel('训练集不平衡比例')
    ax.set_title('CNN−MLP Macro-F1 配对差值（官方测试集，三个种子均值）')
    for i in range(3):
      for j in range(4):ax.text(j,i,f'{delta[i,j]:+.3f}',ha='center',va='center',fontsize=9)
    fig.colorbar(im,ax=ax,label='CNN−MLP Macro-F1 差值');fig.tight_layout();fig.savefig(a.out/'architecture_macro_f1_delta_heatmap.png',dpi=180,bbox_inches='tight');plt.close(fig)
    # MLP vs CNN averaged over seeds, full test set, each condition/strategy.
    with (a.out/'comparison_readme.txt').open('w',encoding='utf-8') as f:
      f.write('MLP结果取 results/reproduction；CNN结果取 results/cnn。\n')
      f.write('每组3个固定随机种子，均值和样本标准差；CNN_minus_MLP为逐种子配对差。\n')
      f.write('test_full是官方完整测试集；test_IR5_aux是固定的IR5辅助测试子集，不可混作训练验证集。\n')
    print('架构比较结果已写入',a.out)
if __name__=='__main__':main()
