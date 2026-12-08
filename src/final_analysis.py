"""Final-study diagnostics from immutable saved scores; no fitting or threshold selection."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, confusion_matrix
from src.refinement_audit import sources, PREFIX
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/final'; FIG=ROOT/'docs/figures_final'
def main():
 OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
 metrics=pd.read_csv(ROOT/'results/deliverable3/evaluation/independently_audited_metrics.csv')
 post=metrics[metrics.time_step.between(44,49)]
 rows=[]; pooled=[]; curves={}
 for model in PREFIX:
  for seed in range(3):
   f,a,*_=sources(model,seed)
   data=pd.concat([pd.read_csv(f).assign(policy='frozen'),pd.read_csv(a)],ignore_index=True)
   for policy,g in data.groupby('policy'):
    g=g[g.time_step.between(44,49)]
    y=g.y.to_numpy(); score=g.score.to_numpy(); pred=g.prediction.to_numpy()
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    r=dict(model=model,policy=policy,seed=seed,n=len(y),illicit=int(y.sum()),pooled_AP=average_precision_score(y,score),tp=int(tp),fp=int(fp),fn=int(fn),tn=int(tn),flagged=int(pred.sum()),precision=tp/(tp+fp) if tp+fp else 0,recall=tp/(tp+fn),F1=2*tp/(2*tp+fp+fn))
    pooled.append(r)
    if policy=='recency' and seed==0:curves[model]=precision_recall_curve(y,score)[:2]
  for policy,g in post[post.model==model].groupby('policy'):
   for b in [1,5,10,20]:
    byseed=g.groupby('seed')[[f'precision_at_{b}pct',f'recall_at_{b}pct']].mean()
    rows.append(dict(model=model,policy=policy,budget_pct=b,macro_precision_mean=byseed.iloc[:,0].mean(),macro_precision_sd=byseed.iloc[:,0].std(),macro_recall_mean=byseed.iloc[:,1].mean(),macro_recall_sd=byseed.iloc[:,1].std()))
 pd.DataFrame(rows).to_csv(OUT/'review_budget_summary.csv',index=False)
 pd.DataFrame(pooled).to_csv(OUT/'pooled_threshold_diagnostics.csv',index=False)
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
 fig,ax=plt.subplots(figsize=(6.7,2.6),layout='constrained')
 for model,color in zip(PREFIX,['#175c8c','#c16a19','#178274']):
  g=pd.DataFrame(rows).query("model==@model and policy=='recency'").sort_values('budget_pct')
  ax.errorbar(g.budget_pct,g.macro_recall_mean,yerr=g.macro_recall_sd,marker='o',capsize=3,label=model,color=color)
 ax.set(xlabel='Review budget (% of known-label transactions per snapshot)',ylabel='Macro recall at budget',ylim=(0,1),xticks=[1,5,10,20]);ax.legend(ncol=3,loc='upper left');ax.grid(alpha=.2)
 for ext in ['pdf','png']:fig.savefig(FIG/f'review_budget.{ext}',dpi=180)
 plt.close(fig)
 fig,ax=plt.subplots(figsize=(3.25,2.5),layout='constrained')
 for model,(p,r) in curves.items():ax.step(r,p,where='post',label=model)
 ax.axhline(145/5317,color='gray',ls=':',label='Observed prevalence')
 ax.set(xlabel='Recall',ylabel='Precision',xlim=(0,1),ylim=(0,1));ax.legend(fontsize=7);ax.grid(alpha=.2)
 for ext in ['pdf','png']:fig.savefig(FIG/f'pooled_pr_seed0.{ext}',dpi=180)
 plt.close(fig)
 # Audit the published example without accessing any checkpoint.
 from src.service import live,example,replay
 e=example();prediction=live(e['features']);assert abs(prediction['score']-.020135866478085518)<1e-5
 r=replay('XGBoost','recency',49,10,0)['metrics'];assert (r['tp'],r['fp'],r['fn'],r['tn'],r['review_k'])==(39,3,17,417,48)
 evidence=dict(status='passed',analysis='retrospective stored-score diagnostics; no new training',budget_rows=len(rows),threshold_rows=len(pooled),post_shift_unique_transactions=5317,post_shift_illicit=145,example=prediction,step49=r)
 (OUT/'verification.json').write_text(json.dumps(evidence,indent=2))
 print(pd.DataFrame(pooled).query("policy=='recency'").round(5).to_string(index=False))
 print(pd.DataFrame(rows).query("policy=='recency' and budget_pct==10").round(5).to_string(index=False))
 print('FINAL DIAGNOSTICS PASSED')
if __name__=='__main__':main()
