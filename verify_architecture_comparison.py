"""核验MLP/CNN汇总、配对比较的组数与均值/标准差。"""
import argparse,csv,json
from pathlib import Path
from statistics import mean,stdev
from prepare_data import ROOT

def read(p):
 with p.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def main():
 p=argparse.ArgumentParser();p.add_argument('--mlp',type=Path,default=ROOT/'results'/'reproduction');p.add_argument('--cnn',type=Path,default=ROOT/'results'/'cnn');p.add_argument('--out',type=Path,default=ROOT/'results'/'architecture_comparison');a=p.parse_args()
 m=read(a.mlp/'scores.csv');c=read(a.cnn/'scores.csv');allr=read(a.out/'all_scores.csv');summ=read(a.out/'summary_mean_sd.csv');pair=read(a.out/'paired_CNN_minus_MLP.csv')
 errors=[]
 if len(m)!=72:errors.append(f'MLP scores rows={len(m)}, expected 72')
 if len(c)!=72:errors.append(f'CNN scores rows={len(c)}, expected 72')
 if len(allr)!=144:errors.append(f'combined rows={len(allr)}, expected 144')
 if len(summ)!=48:errors.append(f'summary rows={len(summ)}, expected 48')
 if len(pair)!=72:errors.append(f'paired rows={len(pair)}, expected 72')
 for arch,data in [('MLP',m),('CNN',c)]:
  for split in ('test_full','test_IR5_aux'):
   for cond in ('IR1','IR5','IR10'):
    for strategy in ('baseline_ce','oversampling','weighted_ce','focal_loss'):
     g=[r for r in data if r['test_split']==split and r['condition']==cond and r['strategy']==strategy]
     if len(g)!=3:errors.append(f'{arch}/{split}/{cond}/{strategy}: n={len(g)}')
     s=[r for r in summ if r['architecture']==arch and r['test_split']==split and r['condition']==cond and r['strategy']==strategy]
     if len(s)!=1:errors.append(f'summary missing/duplicate {arch}/{split}/{cond}/{strategy}');continue
     for metric in ('accuracy','macro_f1','balanced_accuracy','minority_mean_recall','majority_mean_recall'):
      vals=[float(x[metric]) for x in g]
      if abs(float(s[0][metric+'_mean'])-mean(vals))>1e-12 or abs(float(s[0][metric+'_sd'])-stdev(vals))>1e-12:
       errors.append(f'summary mismatch {arch}/{split}/{cond}/{strategy}/{metric}')
 report={'mlp_score_rows':len(m),'cnn_score_rows':len(c),'combined_score_rows':len(allr),'summary_groups':len(summ),'paired_differences':len(pair),'errors':errors,'integrity_passed':not errors}
 (a.out/'verification_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
 print(json.dumps(report,ensure_ascii=False,indent=2))
 if errors:raise SystemExit(1)
if __name__=='__main__':main()
