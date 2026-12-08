"""Losslessly reconstruct omitted auxiliary arrays using local trusted weights. Linux CPU."""
from evaluate import *
def restore(n):
 idx=pd.read_csv(P/'Prediction_Manifest.csv')
 for cond,split in [('val','Validation'),('noise0.2','Testing'),('noise0.5','Testing'),('noise0.8','Testing')]:
  rows=idx[(idx.model==n)&(idx.condition==cond)]
  rows=[r for r in rows.itertuples() if not (R/r.file).exists()]
  if not rows:continue
  x=inputs(read(split),cond);a=fe(x,n)
  for h in rows:
   s=infer(n,load(n,h.seed),a)
   if cond=='val':s=s.astype('f8')
   dest=R/h.file;np.save(dest,s)
   if hashlib.sha256(dest.read_bytes()).hexdigest()!=h.sha256:
    print('Numerical or file format divergence',dest,flush=True)
if __name__=='__main__':
 pool(restore,models)
 idx=pd.read_csv(P/'Prediction_Manifest.csv')
 diffs=[f.file for f in idx.itertuples() if hashlib.sha256((R/f.file).read_bytes()).hexdigest()!=f.sha256]
 print(len(idx),'files checked. Hash mismatches',len(diffs),diffs[:5])
