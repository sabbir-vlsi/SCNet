"""Vector implementation of TSB-AD 1.5 opt, for cross-check against generate_curve."""
import numpy as np
from TSB_AD.evaluation.basic_metrics import generate_curve,basic_metricor
def fast(y,s,w):
 y=y.astype(int);n=len(y);p=y.sum()
 assert 0<p<n
 seq=np.array(basic_metricor().range_convers_new(y))
 a,b=seq.T
 cut=-np.sort(-s)[np.linspace(0,n-1,250).astype(int)]
 rank=np.searchsorted(-cut,-s)
 count=lambda ix:np.bincount(ix,minlength=250).cumsum()
 pred=count(rank);true=count(rank[y==1])
 # A non-event sample with two contributing neighbors has weight 1 after clipping.
 idx=np.where(y==0)[0];j=np.searchsorted(a,idx)
 left=idx-np.r_[-n-w,b][j];right=np.r_[a,2*n+w][j]-idx
 near=np.minimum(left,right);far=np.minimum.reduce([np.maximum(left,right),idx-np.r_[-n-w,-n-w,b][j],np.r_[a,2*n+w,2*n+w][j+1]-idx]);keep=near<=w//2
 near=near[keep];far=far[keep];rr=rank[idx[keep]]
 # Adjacent segment boundaries and the right endpoint need inclusive reduction.
 ends=np.array([rank[i:j+1].min() for i,j in seq])
 res=[]
 for h in range(w//2+1):
  if h:
   ends=np.minimum(ends,np.minimum(rank[(a-h).clip(0)],rank[(b+h).clip(max=n-1)]))
  first=np.r_[0,np.where(b[:-1]+h<a[1:]-h)[0]+1]
  existence=count(np.minimum.reduceat(ends,first))/len(first)
  k=near<=h;d=near[k];both=far[k]<=h
  for width in [2*h,2*h+1]:
   if width>w:break
   extra=np.zeros(250)
   if h:
    weight=np.sqrt(1-d/width);weight[both]=1
    extra=np.bincount(rr[k],weights=weight,minlength=250).cumsum()
   tp=true+extra
   recall=np.minimum(1,tp/(p+extra/2))*existence
   res.append(np.diff(recall,prepend=0)@(tp/pred))
 return np.mean(res)
def official(y,s,w):
 return generate_curve(y.astype(int),s,int(w),'opt',250)[-1]
if __name__=='__main__':
 rng=np.random.default_rng(1701)
 for w in [1,8,17,32,125]:
  for i in range(4):
   y=np.zeros(420,int);y[20:50]=1;y[52:57]=1;y[89:92]=1;y[270:272]=1
   if i%2:y[:5]=1;y[-10:]=1
   s=rng.normal(size=len(y)) if i<2 else rng.integers(0,4,len(y)).astype(float)
   u=fast(y,s,w);v=official(y,s,w);print(w,i,u,v,abs(u-v));assert abs(u-v)<1e-10
