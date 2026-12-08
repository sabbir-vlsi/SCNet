"""Independent fictional dyads. Two-hour bins, 28 days. No person-level target."""
from pathlib import Path
import numpy as np,pandas as pd,hashlib
D=Path('03_Dataset')
N=336
splits={'Training':(110000,1000),'Validation':(220000,300),'Testing':(330000,500),'OOD_Test':(440000,200)}
routine=['exam','work','holiday','illness','travel','routine']
event=['point','context','short','long','collective','period','burst','disruption']
def make(seed,ood=False):
 r=np.random.default_rng(seed);u=r.uniform;t=np.arange(N);d=np.zeros(N,bool);y=np.zeros(N,np.int8)
 # A drifting clock and an independent weekly phase.
 phase=u(0,2*np.pi);week=u(0,2*np.pi);period=u(10,11) if ood else 12
 clock=2*np.pi*t/period+phase+.15*np.sin(2*np.pi*t/84+week)
 level=u(.55,2);amp=u(.35,1.05)
 def rhythm(a):return amp*np.cos(a)+.29*np.cos(2*a+.8)
 k=int(r.integers(6));start=int(r.integers(18,226));width=int(r.integers(20,90))
 d[start:start+width]=1
 scale=[-.75,-.25,.48,-.9,-.3,.2][k]+u(-.35,.35);shift=[.45,1,.8,.2,1.9,1.3][k]*r.choice([-1,1])
 shape=d.astype(float)
 if r.random()<.5:shape=np.convolve(shape,np.ones(9)/9,'same');d=shape>0
 if ood:
  shape[200:]+= .7;d[200:]=True
 z=r.normal(0,.26 if not ood else .45,N)
 for j in range(1,N):z[j]+=.62*z[j-1]
 lograte=level+rhythm(clock+shift*shape)+u(.1,.45)*np.cos(2*np.pi*t/84+week)+scale*shape+z
 # Ordinary temporary inactivity.
 for _ in range(r.integers(1,4)):
  p=r.integers(0,N-6);lograte[p:p+r.integers(1,7)]-=u(.5,2)
 events=[]
 if r.random()>.10:
  for _ in range(2):
   a=int(r.integers(8));lo,hi=[(1,1),(3,12),(2,6),(25,60),(8,26),(14,46),(4,16),(6,35)][a]
   if ood and a in [3,5]:lo,hi=60,96
   w=int(r.integers(lo,hi+1))
   for retry in range(100):
    p=int(r.integers(0,N-w+1))
    if not y[max(0,p-2):p+w+2].any():break
   else:raise RuntimeError(seed)
   sl=slice(p,p+w);j=np.arange(w);v=u(.65,1.65);sign=r.choice([-1,1])
   if a==0:delta=sign*(v+.8)
   elif a==1:delta=rhythm(clock[sl]+2.3)-rhythm(clock[sl])
   elif a in [2,3]:delta=sign*v
   elif a==4:delta=sign*v*(.4+.6*np.cos(np.pi*j))
   elif a==5:delta=rhythm(clock[sl]+.66*j)-rhythm(clock[sl])
   elif a==6:delta=(r.random(w)<.45)*(v+.55)
   else:delta=-v-1.1
   lograte[sl]+=delta;y[sl]=a+1;events.append(f'{event[a]}@{p}+{w}')
 rate=np.exp(np.clip(lograte,-4,4.5));x=r.poisson(rate).astype('i2')
 gap=r.exponential(120/rate);delay=r.lognormal(3.1-.35*lograte,.58);duration=r.gamma(2,1.7*np.sqrt(rate))
 return x,y,d,np.stack([gap,delay,duration]).astype('f'),[seed,routine[k],start,width,period,level,amp,shift,scale,'|'.join(events)]
def build():
 D.mkdir(exist_ok=True);meta=[];manifest=[]
 for name,(start,count) in splits.items():
  a=[make(start+i,name=='OOD_Test') for i in range(count)]
  x,y,d,aux,info=zip(*a);path=D/(name+'_Dataset');path.mkdir(exist_ok=True)
  np.savez_compressed(path/'signals.npz',x=x,event=y,y=np.array(y)>0,drift=d,aux=aux,id=np.arange(start,start+count))
  for i,row in enumerate(info):
   meta.append([name,*row]);manifest.append([name,row[0],i,hashlib.sha256(x[i].tobytes()).hexdigest(),sum(y[i]>0),sum(d[i])])
 m=pd.DataFrame(manifest,columns=['split','seed','row','count_sha256','positive_bins','drift_bins']);assert m.seed.is_unique and m.count_sha256.is_unique
 m.to_csv(D/'Split_Manifest.csv',index=False)
 pd.DataFrame(meta,columns=['split','seed','routine','onset','width','period','level','amplitude','shift','scale','events']).to_csv(D/'Dataset_Metadata.csv',index=False)
if __name__=='__main__':build()
