"""Run in the package root after training or with supplied outputs."""
from research import *
from sklearn.metrics import average_precision_score,roc_auc_score
from Dataset_Generation import make,splits
def verify():
 manifest=pd.read_csv('03_Dataset/Split_Manifest.csv')
 assert manifest.seed.is_unique and manifest.count_sha256.is_unique and len(manifest)==2000
 for name,(base,num) in splits.items():
  z=read(name)
  for i in range(num):
   x,y,d,u,_=make(base+i,name=='OOD_Test')
   for a,b in [(x,z['x'][i]),(y,z['event'][i]),(y>0,z['y'][i]),(d,z['drift'][i]),(u,z['aux'][i])]:np.testing.assert_array_equal(a,b)
 print('Regeneration passed for all 2000 records.')
 # Independent direct sums with reflected values and absolute phase indices.
 a=transform(read('Training')['x'][:3]);f=fe(a,'Coherent');r=a-np.tile(np.median(a.reshape(3,28,12),axis=1),28)
 for t in range(336):
  j=np.arange(t-24,t+24);zz=np.pad(r,((0,0),(24,24)),mode='reflect')[:,j+24]*np.exp(-2j*np.pi*j/12)
  u=zz[:,18:30].mean(1);v=np.delete(zz,np.s_[18:30],axis=1).mean(1);den=abs(u)**2+abs(v)**2+.03;b=2*u*v.conj()/den
  np.testing.assert_allclose(f[:,t,16:],np.c_[b.real,b.imag,abs(u-v)**2/den,abs(v)],atol=3e-6)
 print('Nested subtraction matches direct exterior projection at 1008 positions.')
 va=read('Validation');q=pd.read_csv(O/'Calibration.csv');runs=pd.read_csv(O/'All_Runs.csv')
 for h in q.itertuples():
  v=np.load(R/f'{h.model}_{h.seed}_val.npy');np.testing.assert_allclose(cut(va['y'][150:],v[150:]),h.threshold,atol=1e-8)
  np.testing.assert_allclose(ap(va['y'][:150].ravel(),v[:150].ravel()),h.val_ap)
 for h in runs.itertuples():
  z=read('OOD_Test' if h.condition=='ood' else 'Testing');y=z['y'];d=z['drift'];s=np.load(R/f'{h.model}_{h.seed}_{h.condition}.npy');p=s>=h.threshold
  assert np.isfinite(s).all()
  a=[(y==p).mean(),y[p].mean(),p[y].mean(),2*y[p].sum()/(p.sum()+y.sum()),roc_auc_score(y.ravel(),s.ravel()),average_precision_score(y.ravel(),s.ravel()),p[~y].mean(),p[d&~y].mean(),p[d&y].mean()]
  np.testing.assert_allclose(a,[h.accuracy,h.precision,h.recall,h.f1,h.auroc,h.ap,h.fpr,h.drift_fpr,h.drift_recall],atol=1e-8)
 print('98 validation thresholds and 346 raw-score rows verified.')
 a=pd.read_csv(O/'Official_VUS_Checks.csv');assert len(a)==132 and a.abs_error.max()<1e-9
 print('132 reference comparisons. Maximum absolute difference',a.abs_error.max())
if __name__=='__main__':verify()
