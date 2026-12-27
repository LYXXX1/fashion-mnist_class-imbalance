"""从CNN预测生成混淆矩阵、误分类清单与示例图。"""
import argparse,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from font_config import configure_chinese_font
from prepare_data import ROOT,DATA,load_idx
from evaluate import write_rows

NAMES=['T恤/上衣','裤子','套头衫','连衣裙','外套','凉鞋','衬衫','运动鞋','包','短靴']
def main():
 configure_chinese_font()
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'results'/'cnn');a=p.parse_args()
 predfile=np.load(a.out/'predictions.npz'); y=predfile['labels']; x=load_idx(DATA/'t10k-images-idx3-ubyte.gz',(10000,28,28));
 # Representative IR10 baseline seed 42 for interpretable diagnostic display.
 key='IR10_baseline_ce_s42'; pred=predfile[key]
 mat=np.zeros((10,10),dtype=int)
 for t,q in zip(y,pred):mat[t,q]+=1
 fig,ax=plt.subplots(figsize=(8,6.5));im=ax.imshow(mat,cmap='Blues');ax.set_xticks(range(10),NAMES,rotation=45,ha='right');ax.set_yticks(range(10),NAMES);ax.set_xlabel('预测类别');ax.set_ylabel('真实类别');ax.set_title('CNN：IR10基线（seed=42）官方测试集混淆矩阵');fig.colorbar(im,ax=ax,label='样本数量');fig.tight_layout();fig.savefig(a.out/'confusion_IR10_baseline_s42.png',dpi=180);plt.close(fig)
 errs=np.flatnonzero(pred!=y);rows=[]
 for i in errs[:min(200,len(errs))]:rows.append({'test_index':int(i),'true_label':int(y[i]),'true_name':NAMES[int(y[i])],'pred_label':int(pred[i]),'pred_name':NAMES[int(pred[i])]})
 write_rows(a.out/'error_cases_IR10_baseline_s42.csv',rows)
 chosen=[]
 # choose first example for frequent confusion pairs, then fill with random errors
 for t,q in [(6,0),(2,4),(4,6),(0,6),(6,2),(2,6),(3,0),(0,2)]:
  ids=np.flatnonzero((y==t)&(pred==q))
  if len(ids):chosen.append(int(ids[0]))
 for i in errs:
  if len(chosen)>=12:break
  if int(i) not in chosen:chosen.append(int(i))
 chosen=chosen[:12]
 fig,axs=plt.subplots(3,4,figsize=(9,7))
 for ax,i in zip(axs.flat,chosen):
  ax.imshow(x[i],cmap='gray');ax.set_title(f'真:{NAMES[int(y[i])]}\n预测:{NAMES[int(pred[i])]}',fontsize=8);ax.axis('off')
 for ax in axs.flat[len(chosen):]:ax.axis('off')
 fig.suptitle('CNN误分类样本示例：IR10基线 seed=42');fig.tight_layout();fig.savefig(a.out/'error_examples_IR10_baseline_s42.png',dpi=180);plt.close(fig)
 print('CNN诊断图表已生成，误分类总数=',len(errs))
if __name__=='__main__':main()
