"""核验CNN实验是否完整，并从冻结预测复算测试指标。"""
import argparse,csv,json
from pathlib import Path
import numpy as np
from evaluate import metrics
from train_cnn import read_plan
from prepare_data import ROOT,DATA,load_idx

def rows(path):
 with path.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'results'/'cnn');a=p.parse_args()
 plan=read_plan();missing=[]
 for r in plan:
  k=r['run_id']
  for sub,ext in [('checkpoints','pt'),('history','csv'),('metadata','json')]:
   if not (a.out/sub/f'{k}.{ext}').exists():missing.append(f'{sub}/{k}.{ext}')
 report={'planned_runs':len(plan),'missing_files':missing,'checkpoint_count':len(list((a.out/'checkpoints').glob('*.pt'))) if (a.out/'checkpoints').exists() else 0}
 score_path=a.out/'scores.csv';pred_path=a.out/'predictions.npz'
 if score_path.exists() and pred_path.exists():
  scores=rows(score_path); pred=np.load(pred_path); labels=pred['labels']; bad=[]
  for r in scores:
   if r['test_split']=='test_full': idx=np.arange(10000)
   else:
    with np.load(ROOT/'results'/'split_indices.npz') as z:idx=z['test_IR5_aux']
   calc,_=metrics(labels[idx],pred[r['run_id']][idx])
   for k,v in calc.items():
    if abs(float(r[k])-v)>1e-12:bad.append({'run_id':r['run_id'],'split':r['test_split'],'metric':k,'stored':float(r[k]),'recomputed':v})
  report.update({'score_rows':len(scores),'prediction_models':len([k for k in pred.files if k!='labels']),'metric_recalculation_errors':bad})
 report['integrity_passed']=not missing and report.get('score_rows')==72 and not report.get('metric_recalculation_errors')
 (a.out/'verification_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
 print(json.dumps(report,ensure_ascii=False,indent=2))
 if not report['integrity_passed']:raise SystemExit(1)
if __name__=='__main__':main()
