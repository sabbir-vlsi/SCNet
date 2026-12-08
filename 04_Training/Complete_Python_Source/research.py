from pathlib import Path
import os,time,sys,hashlib,json,joblib
import numpy as np,pandas as pd,torch
from torch import nn
from scipy.ndimage import uniform_filter1d
from sklearn.metrics import average_precision_score as ap,precision_recall_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import IsolationForest
from legacy import features,flank
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
P=Path('06_Model_Checkpoints');W=P/'Trained_Model_Weights';L=P/'Training_Logs';R=P/'Raw_Predictions';O=Path('05_Experimental_Results')
for f in [W,L,R,O]:f.mkdir(exist_ok=True,parents=True)
SEEDS=[7,19,37,49,91]
models=['Time20','Coherent','Matched','Moments48','SCNet4','NoFFT','NoClock','Short','Long','Span24','Span48','CNN','LSTM','SingleEMA','DualEMA','SCNet2','SCNet3','Autoencoder','Logistic','IForest','StatFFT','SR']
stress=['Time20','Coherent','Span48','Matched','Moments48','SCNet4','NoFFT','CNN','SingleEMA','SCNet3']
def read(name):return dict(np.load('03_Dataset/'+name+'_Dataset/signals.npz'))
def transform(x):return np.log1p(x.astype('f'))
def fe(x,n):
 if n in ['SCNet2','SingleEMA','DualEMA']:return np.stack([features(z)['SCNet_v2' if n=='SCNet2' else n] for z in x]).astype('f')
 if n=='SCNet3':return np.stack([flank(z)['SCNet3'] for z in x]).astype('f')
 dx=np.diff(x,axis=1,prepend=x[:,:1])
 if n in ['CNN','LSTM']:return np.stack([x,dx],-1)
 if n=='Autoencoder':return np.lib.stride_tricks.sliding_window_view(np.pad(x,((0,0),(12,11)),mode='reflect'),24,axis=1).copy()
 if n=='SR':
  z=np.fft.fft(x,axis=1);a=np.log(abs(z)+1e-8)
  return abs(np.fft.ifft(np.exp(a-uniform_filter1d(a,5,axis=1,mode='wrap')+1j*np.angle(z)),axis=1))[...,None].astype('f')
 base=np.tile(np.median(x.reshape(len(x),28,12),axis=1),28)
 r=x-base if n!='NoClock' else x-x.mean(1,keepdims=True)
 cols=[x,dx,r,abs(r)];hz=[]
 for w in [12,{'Span24':24,'Span48':48,'Coherent':48,'Time20':48,'Matched':48,'Moments48':48}.get(n,36)]:
  if (n=='Short' and w>12) or (n=='Long' and w==12):continue
  a=np.lib.stride_tricks.sliding_window_view(np.pad(r,((0,0),(w//2,w//2-1)),mode='reflect'),w,axis=1)
  m=a.mean(-1);energy=(a*a).mean(-1)
  cols.extend([m,energy])
  if n in ['NoFFT','Moments48','Matched','Time20']:
   if n=='Time20':cols.extend([a.std(-1),(a>0).mean(-1)])
   if n in ['Matched','Time20']:cols.extend([a.min(-1),a.max(-1),np.abs(a).mean(-1),np.abs(np.diff(a,axis=-1)).mean(-1)])
   continue
  # Daily phase relative to absolute clock. This is the harmonic of the residual.
  k=w//12;f=np.fft.rfft(a,axis=-1)/w
  h=f[:,:,k]*np.exp(-2j*np.pi*(np.arange(x.shape[1])-w//2)/12)
  hz.append(h)
  q=2*abs(h)**2/(energy+.03)
  cols.extend([h.real,h.imag,q,2*abs(f[:,:,2*k])**2/(energy+.03)])
  if n=='StatFFT':return (energy-m*m+.5*m*m+2*abs(h)**2)[...,None].astype('f')
 if n=='Coherent':
  # Disjoint outer support reconstructed from nested harmonic projections.
  u,v=hz;outer=(4*v-u)/3
  den=abs(u)**2+abs(outer)**2+.03
  corr=u*np.conj(outer)
  cols.extend([2*corr.real/den,2*corr.imag/den,abs(u-outer)**2/den,abs(outer)])
 return np.stack(cols,-1).astype('f')
class Scorer(nn.Module):
 def __init__(self,n,c):
  super().__init__();self.n=n
  if n=='LSTM':self.rnn=nn.LSTM(c,12,batch_first=True,bidirectional=True);self.head=nn.Linear(24,1)
  elif n=='Autoencoder':self.net=nn.Sequential(nn.Linear(c,12),nn.GELU(),nn.Linear(12,4),nn.GELU(),nn.Linear(4,12),nn.GELU(),nn.Linear(12,c))
  else:self.net=nn.Sequential(nn.Conv1d(c,16,5,padding=2),nn.GELU(),nn.Conv1d(16,16,5,padding=2),nn.GELU(),nn.Conv1d(16,1,1))
 def forward(self,x):
  if self.n=='LSTM':return self.head(self.rnn(x)[0]).squeeze(-1)
  if self.n=='Autoencoder':return ((self.net(x)-x)**2).mean(-1)
  return self.net(x.transpose(1,2)).squeeze(1)
def scales(a):
 m=a.mean((0,1));sd=np.maximum(a.std((0,1)),1e-5);return m,sd
def scale(a,m,sd):return np.clip((a-m)/sd,-12,12)
def flat(z):return z.reshape(-1,z.shape[-1])
@torch.no_grad()
def infer(n,obj,a):
 if n in ['StatFFT','SR']:return a[:,:,0]
 net,m,sd=obj;z=scale(a,m,sd)
 if n=='IForest':return -net.score_samples(flat(z)).reshape(z.shape[:2])
 if n=='Logistic':return net.decision_function(flat(z)).reshape(z.shape[:2])
 return torch.cat([net(t) for t in torch.from_numpy(z).split(64)]).numpy()
def cut(y,s):
 p,r,t=precision_recall_curve(y.ravel(),s.ravel());return float(t[np.argmax(2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-10))])
def fit(n):
 tr=read('Training');val=read('Validation');x=fe(transform(tr['x']),n);v=fe(transform(val['x']),n);y=tr['y'];yv=val['y'];m,sd=scales(x);a=scale(x,m,sd);c=a.shape[-1];rows=[];hist=[]
 for seed in ([0] if n in ['StatFFT','SR','Logistic'] else SEEDS):
  key=f'{n}_{seed}';torch.manual_seed(seed);start=time.perf_counter();params=0;bestep=0;obj=None
  if n in ['Logistic','IForest']:
   if n=='Logistic':net=LogisticRegression(max_iter=400,class_weight='balanced').fit(flat(a),y.ravel());params=c+1
   else:net=IsolationForest(n_estimators=100,max_samples=256,random_state=seed,n_jobs=1).fit(flat(a));params=np.nan
   obj=(net,m,sd);joblib.dump(obj,W/(key+'.joblib'))
  elif n not in ['StatFFT','SR']:
   net=Scorer(n,c);params=sum(p.numel() for p in net.parameters());opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.0001)
   loss=nn.BCEWithLogitsLoss(pos_weight=torch.tensor((~y).sum()/y.sum(),dtype=torch.float32))
   aa=torch.from_numpy(a);yy=torch.from_numpy(y.astype('f'));best=-1
   for ep in range(1,11):
    ls=[]
    for ids in torch.randperm(len(y)).split(32):
     opt.zero_grad();z=net(aa[ids]);err=z.mean() if n=='Autoencoder' else loss(z,yy[ids]);err.backward();opt.step();ls.append(err.item())
    s=infer(n,(net,m,sd),v[:150]);score=ap(yv[:150].ravel(),s.ravel());hist.append([n,seed,ep,np.mean(ls),score])
    if score>best:best=score;bestep=ep;state={k:t.detach().clone() for k,t in net.state_dict().items()}
    if ep-bestep>=3:break
   net.load_state_dict(state);obj=(net,m,sd);torch.save((state,m.tolist(),sd.tolist()),W/(key+'.pt'))
  elapsed=time.perf_counter()-start
  sv=infer(n,obj,v);np.save(R/(key+'_val.npy'),sv.astype('f8'))
  th=cut(yv[150:],sv[150:]);score=ap(yv[:150].ravel(),sv[:150].ravel())
  rows.append([n,seed,params,c,bestep,elapsed,score,th]);print(key,score,flush=True)
  pd.DataFrame(rows,columns=['model','seed','parameters','channels','epoch','train_s','val_ap','threshold']).to_csv(L/(n+'.csv'),index=False)
  if hist:pd.DataFrame(hist,columns=['model','seed','epoch','loss','val_ap']).to_csv(L/(n+'_epochs.csv'),index=False)
def load(n,k):
 key=f'{n}_{k}'
 if n in ['SR','StatFFT']:return None
 if n in ['IForest','Logistic']:return joblib.load(W/(key+'.joblib'))
 state,m,sd=torch.load(W/(key+'.pt'),map_location='cpu',weights_only=True);net=Scorer(n,len(m));net.load_state_dict(state)
 return net.eval(),np.array(m,'f'),np.array(sd,'f')
def pool(fn,items):
 from multiprocessing import get_context
 with get_context('fork').Pool(int(os.getenv('SC_WORKERS','4'))) as p:list(p.imap_unordered(fn,items))
if __name__=='__main__':pool(fit,models)
