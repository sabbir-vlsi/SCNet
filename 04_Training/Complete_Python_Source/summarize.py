from evaluate import *
from scipy.stats import bootstrap
from Dataset_Generation import event
metrics=['accuracy','precision','recall','f1','auroc','ap','vus_pr','fpr','drift_fpr','drift_recall']
def process(n):
 rec=[];dur=[];errors=[];cal=pd.read_csv(L/(n+'.csv'))
 for cond,split in [('test','Testing'),('ood','OOD_Test')]:
  z=read(split);y=z['y'];d=z['drift'];a=z['event']
  for row in cal.itertuples():
   s=np.load(R/f'{n}_{row.seed}_{cond}.npy');pred=s>=row.threshold
   for i,idx in enumerate(z['id']):
    t=y[i];b=d[i];p=pred[i];pos=t&b;neg=~t&b
    if n in ['Coherent','Time20','Span48','CNN','SCNet3','Moments48']:
     rec.append([n,row.seed,cond,idx,ap(t,s[i]) if t.any() else np.nan,div(2*(t&p).sum(),t.sum()+p.sum()) if t.any() else np.nan,div((p&neg).sum(),neg.sum()),div((p&pos).sum(),pos.sum()),(p&~t).sum(),(t&~p).sum()])
    for j,k in zip(np.where(np.diff(np.r_[0,t.astype(int),0])==1)[0],np.where(np.diff(np.r_[0,t.astype(int),0])==-1)[0]):
     dur.append([n,row.seed,cond,idx,event[a[i,j]-1],k-j,p[j:k].mean(),p[j:k].any()])
 return rec,dur
def stats(df):
 rng=np.random.default_rng(414);out=[]
 for cond,g in df.groupby('condition'):
  for m in ['ap','f1','drift_fpr','drift_recall']:
   w=g.pivot_table(index='id',columns='model',values=m)
   for n in ['Time20','Span48','CNN','SCNet3','Moments48']:
    v=(w.Coherent-w[n]).dropna().values;mu=v.mean();b=np.concatenate([rng.choice(v,(500,len(v))).mean(1) for _ in range(20)])
    null=np.concatenate([rng.choice([-1,1],(500,len(v)))@v for _ in range(40)])
    out.append([cond,m,n,len(v),mu,*np.quantile(b,[.025,.975]),(1+(abs(null)>=abs(v.sum())-1e-12).sum())/20001])
 r=pd.DataFrame(out,columns=['condition','metric','reference','records','difference','ci_low','ci_high','p']);ix=r.p.argsort().values;r.loc[ix,'holm']=np.minimum(1,np.maximum.accumulate(r.p.values[ix]*np.arange(len(r),0,-1)));r.to_csv(O/'Statistical_Analysis.csv',index=False)
def run():
 from multiprocessing import get_context
 with get_context('fork').Pool(int(os.getenv('SC_WORKERS','4'))) as p:ans=p.map(process,models)
 rec=pd.DataFrame([r for a,b in ans for r in a],columns=['model','seed','condition','id','ap','f1','drift_fpr','drift_recall','fp','fn'])
 rec.to_csv(O/'Record_Results.csv',index=False);stats(rec)
 dur=pd.DataFrame([r for a,b in ans for r in b],columns=['model','seed','condition','id','type','length','recall','hit'])
 dur['bin']=pd.cut(dur.length,[0,1,6,24,60,100],labels=['1','2-6','7-24','25-60','61-96'])
 for c in ['type','bin']:
  dur.groupby(['condition','model','seed',c],observed=True).agg(events=('id','size'),event_recall=('recall','mean'),any_hit=('hit','mean')).to_csv(O/(c+'_analysis.csv'))
 rec.query('model=="Coherent"').groupby(['condition','id'])[['fp','fn']].mean().reset_index().merge(pd.read_csv('03_Dataset/Dataset_Metadata.csv'),left_on='id',right_on='seed').sort_values('fn',ascending=False).to_csv(O/'Failure_Cases.csv',index=False)
 runs=pd.concat([pd.read_csv(O/(n+'_runs.csv')) for n in models],ignore_index=True);runs.to_csv(O/'All_Runs.csv',index=False)
 agg=runs.groupby(['condition','model'])[metrics].agg(['mean','std']);agg.columns=['_'.join(c) for c in agg.columns]
 agg.loc['test'].sort_values('ap_mean',ascending=False).to_csv(O/'Baseline_Comparison.csv')
 agg.loc['test'].loc[models[:12]].to_csv(O/'Ablation_Results.csv');agg.to_csv(O/'Robustness_Results.csv')
 runs.query('model=="Coherent"').to_csv(O/'Proposed_Model_Results.csv',index=False)
 cost=runs.query("condition=='test'").merge(pd.read_csv(O/'Calibration.csv'),on=['model','seed'],suffixes=('','_val'));cost['ms_per_record']=cost.front_ms+cost.forward_ms
 cost['MAC_per_bin']=cost.apply(lambda r:4*12*2*(r.channels+12)+24 if r.model=='LSTM' else (672 if r.model=='Autoencoder' else (r.channels if r.model=='Logistic' else (np.nan if r.model in ['IForest','StatFFT','SR'] else 80*r.channels+1296))),axis=1)
 cost.to_csv(O/'Computational_Complexity.csv',index=False)
 checks=pd.concat([pd.read_csv(O/(n+'_checks.csv')) for n in models]);checks.to_csv(O/'Official_VUS_Checks.csv',index=False)
 print(len(runs),'runs',len(checks),'direct VUS checks',checks.abs_error.max())
if __name__=='__main__':run()
