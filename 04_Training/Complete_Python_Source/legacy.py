import numpy as np
from scipy.signal import lfilter
from scipy.fft import rfft
FAST=.1
SLOW=.01
def ema(x,a):
    # B[t] = a P[t] + (1-a) B[t-1], initial B[-1]=P[0].
    return lfilter([a],[1,-(1-a)],x,axis=0,zi=((1-a)*x[0])[None,:])[0]

def features(x):
    # Centered STFT, offline only (future samples within window).
    x=np.asarray(x,dtype='float64'); w=np.lib.stride_tricks.sliding_window_view(np.pad(x,(16,15),mode='reflect'),32)
    p=np.log1p(np.abs(np.fft.rfft(w*np.hanning(32),n=64,axis=1))**2); bf=ema(p,FAST); bs=ema(p,SLOW)
    prev=np.vstack([bs[:1],bs[:-1]]); var=ema((p-prev)**2,SLOW)
    dual=np.log1p((bf-bs)**2/(var+.03)); single=np.log1p((p-prev)**2/(var+.03)); dp=np.diff(p,axis=0,prepend=p[:1]); raw=x[:,None]; dx=np.diff(x,prepend=x[0])[:,None]
    return {'TimeCNN':np.c_[raw,dx],'SpectralCNN':np.c_[p,dp],'SingleEMA':np.c_[p,dp,single],'DualEMA':np.c_[p,dp,dual],'SCNet_v2':np.c_[p,dp,dual,single,raw,dx]}
def bands(x,n):
 w=np.lib.stride_tricks.sliding_window_view(np.pad(x,(n//2,n//2-1),mode='reflect'),n)
 h=np.hanning(n).astype('f')
 p=abs(rfft(w*h,axis=1)/h.sum())**2
 k=n//8
 return np.log(1e-5+np.stack([p[:,0],p[:,1:k+1].sum(1),p[:,k+1:2*k+1].sum(1),p[:,2*k+1:].sum(1)],1))
def flank(x):
 sets=[];inn=[]
 for n in (16,64):
  e=bands(x,n);l=e-np.take(e,np.maximum(0,np.arange(len(e))-n),0);r=e-np.take(e,np.minimum(len(e)-1,np.arange(len(e))+n),0)
  g=np.sign(l)*np.maximum(0,np.minimum(abs(l),np.sign(l)*r))
  slow=ema(e,.01);u=e-np.vstack([slow[:1],slow[:-1]]);inn.append(np.log1p(u*u/(.03+ema(u*u,.01))))
  sets.append((np.c_[g,(l+r)/2],np.c_[l,l],np.c_[(l+r)/2,(l+r)/2]))
 a,b=sets
 return dict(SCNet3=np.c_[a[0],b[0],inn[0],inn[1]],Innov=np.c_[inn[0],inn[1]],Flank=np.c_[a[0],b[0]],Left=np.c_[a[1],b[1]],NoGate=np.c_[a[2],b[2]],Short=np.c_[a[0],a[0]],Long=np.c_[b[0],b[0]])
