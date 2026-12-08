"""Exploratory drift-specific calibration. No evaluation labels set thresholds."""
from research import *
def run():
 z=read('Validation');neg=(z['drift']&~z['y'])[150:]
 thresholds=[]
 for row in pd.read_csv(O/'Calibration.csv').itertuples():
  key=f'{row.model}_{row.seed}';q=np.load(R/(key+'_val.npy'))[150:][neg]
  # Strictly exceed the empirical 95th percentile, with conservative handling of ties.
  th=float(np.quantile(q,.95,method='higher'));thresholds.append((row.model,row.seed,th,(q>th).mean()))
 pd.DataFrame(thresholds,columns=['model','seed','strict_cutoff','cal_fpr']).to_csv(O/'Drift_Cutoffs.csv',index=False)
 rows=[]
 for cond,split in [('test','Testing'),('ood','OOD_Test')]:
  d=read(split);b=d['drift'];y=d['y']
  for n,k,t,r in thresholds:
   p=np.load(R/f'{n}_{k}_{cond}.npy')>t
   rows.append([cond,n,k,r,p[b&~y].mean(),p[b&y].mean(),p[~y].mean(),p[y].mean(),2*(p&y).sum()/(p.sum()+y.sum())])
 out=pd.DataFrame(rows,columns=['condition','model','seed','cal_fpr','drift_fpr','drift_recall','fpr','recall','f1'])
 out.to_csv(O/'Drift_Operating_Point.csv',index=False)
 print(out[out.model.isin(['Time20','Coherent','SCNet2','CNN'])].groupby(['condition','model']).mean(numeric_only=True).round(4).to_string())
if __name__=='__main__':run()
