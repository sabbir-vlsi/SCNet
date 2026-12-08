"""Independent archived-data check; no training or unsafe model deserialization."""
from pathlib import Path
import sys, hashlib
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
sys.path.insert(0,str(Path('03_Dataset').resolve()))
from Dataset_Generation import make,splits
D=Path('03_Dataset'); O=Path('05_Experimental_Results'); R=Path('06_Model_Checkpoints/Raw_Predictions')
m=pd.read_csv(D/'Split_Manifest.csv'); assert m.seed.is_unique and m.count_sha256.is_unique
sets={}
for split,(start,n) in splits.items():
 with np.load(D/(split+'_Dataset')/'signals.npz') as z: sets[split]=dict(z)
 z=sets[split]; a=m[m.split==split].sort_values('row'); assert len(a)==n
 for i in range(n):
  x,e,d,u,_=make(start+i,split=='OOD_Test')
  for k,v in [('x',x),('event',e),('y',e>0),('drift',d),('aux',u)]: np.testing.assert_array_equal(z[k][i],v)
  assert z['id'][i]==start+i==a.iloc[i].seed and hashlib.sha256(x.tobytes()).hexdigest()==a.iloc[i].count_sha256
 print(split,n,'records;',int(z['y'].sum()),'positive bins;',int(z['drift'].sum()),'drift bins')
print('PASS: all 2000 regenerated and cross-split counts distinct.')
idx=pd.read_csv('06_Model_Checkpoints/Prediction_Manifest.csv'); checked=0
for h in idx.itertuples():
 p=R/h.file
 assert p.exists()==h.included
 if p.exists():
  assert hashlib.sha256(p.read_bytes()).hexdigest()==h.sha256
  assert np.isfinite(np.load(p,allow_pickle=False)).all();checked+=1
print('PASS:',checked,'included prediction files hash-verified;',len(idx)-checked,'omitted arrays not restored.')
cal=pd.read_csv(O/'Calibration.csv'); val=sets['Validation']; nc=0
for h in cal.itertuples():
 p=R/f'{h.model}_{h.seed}_val.npy'
 if not p.exists():continue
 s=np.load(p);y=val['y'];p1,r,t=precision_recall_curve(y[150:].ravel(),s[150:].ravel());th=t[np.argmax(2*p1[:-1]*r[:-1]/np.maximum(p1[:-1]+r[:-1],1e-10))]
 np.testing.assert_allclose([th,average_precision_score(y[:150].ravel(),s[:150].ravel())],[h.threshold,h.val_ap],rtol=1e-7,atol=1e-8);nc+=1
print('PASS:',nc,'available validation cutoffs and selection AP independently verified.')
runs=pd.read_csv(O/'All_Runs.csv'); nrows=0
for h in runs.itertuples():
 p=R/f'{h.model}_{h.seed}_{h.condition}.npy'
 if not p.exists():continue
 z=sets['OOD_Test' if h.condition=='ood' else 'Testing'];y=z['y'];d=z['drift'];s=np.load(p);b=s>=h.threshold
 assert s.shape==y.shape
 tp=(b&y).sum();fp=(b&~y).sum()
 actual=[(y==b).mean(),tp/(tp+fp),tp/y.sum(),2*tp/(b.sum()+y.sum()),roc_auc_score(y.ravel(),s.ravel()),average_precision_score(y.ravel(),s.ravel()),b[~y].mean(),b[d&~y].mean(),b[d&y].mean()]
 np.testing.assert_allclose(actual,[h.accuracy,h.precision,h.recall,h.f1,h.auroc,h.ap,h.fpr,h.drift_fpr,h.drift_recall],atol=1e-8,rtol=1e-7)
 th=cal[(cal.model==h.model)&(cal.seed==h.seed)].threshold.iloc[0];np.testing.assert_allclose(th,h.threshold,atol=1e-8);nrows+=1
print('PASS:',nrows,'available metric rows and cutoff joins; VUS-PR not independently recomputed.')
print(runs[runs.model.isin(['Coherent','Time20','Span48','SingleEMA','CNN']) & runs.condition.isin(['test','ood'])].groupby(['model','condition'])[['ap','f1','drift_fpr','drift_recall']].mean().to_string())
print('No new training, public benchmark, restored omitted arrays or checkpoint inference performed.')
