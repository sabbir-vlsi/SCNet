from research import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import stft
from sklearn.metrics import roc_curve
from matplotlib.patches import FancyBboxPatch
figdir=Path('07_Figures');pdf=figdir/'Vector_PDF_Figures';png=figdir/'High_Resolution_PNG_Figures'
for f in (pdf,png):f.mkdir(parents=True,exist_ok=True)
mpl.rcParams.update({'pdf.fonttype':42,'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#20394a','axes.titleweight':'bold','axes.titlelocation':'left','legend.frameon':False,'legend.fontsize':8,'axes.axisbelow':True})
blue='#14496B';teal='#007F76';red='#C3481C';gold='#997020';grey='#65788B'
chosen=['Coherent','Time20','SCNet2','CNN'];colors=[red,teal,blue,grey]
def save(f,n):
 f.savefig(pdf/(n+'.pdf'),bbox_inches='tight');f.savefig(png/(n+'.png'),dpi=420,bbox_inches='tight');plt.close(f)
def sub(w=7,h=3):return plt.subplots(figsize=(w,h),layout='constrained')
def main():
 z=read('Testing');i=next(i for i,y in enumerate(z['y']) if y.any() and (y&z['drift'][i]).any() and (~z['drift'][i]&y).any())
 x=z['x'][i];u=np.arange(336)/12;d=z['drift'][i];y=z['y'][i]
 f,ax=sub(7,3.1);ax.set(xlim=(0,10),ylim=(0,5));ax.axis('off')
 for j,(a,b,s) in enumerate([(0.1,3.05,'Fictional counts\n336 two-hour bins'),(3.53,3.05,'Clock median\nlog-count residual'),(6.96,3.05,'12 and 48 bins\ncomplex harmonics'),(6.96,.55,'Core vs. outer\nphase agreement'),(3.53,.55,'20 channels\n2 temporal layers'),(.1,.55,'Point scores\nvalidation cutoff')]):
  col=[blue,blue,teal,teal,blue,red][j];ax.add_patch(FancyBboxPatch((a,b),2.85,1.28,boxstyle='round,pad=.04,rounding_size=.1',facecolor=col,edgecolor='none'));ax.text(a+1.425,b+.64,s,ha='center',va='center',color='white',fontsize=9.2)
 for x1,y1,x2,y2 in [(2.98,3.69,3.48,3.69),(6.42,3.69,6.91,3.69),(8.38,3,8.38,1.88),(6.91,1.19,6.42,1.19),(3.48,1.19,2.98,1.19)]:
  ax.annotate('',(x2,y2),(x1,y1),arrowprops=dict(arrowstyle='->',color=blue,lw=1.4))
 save(f,'01_method')
 f,axs=plt.subplots(3,1,figsize=(7,4.1),sharex=True,layout='constrained')
 for ax,v,l in zip(axs,[x,z['aux'][i,1],z['aux'][i,2]],['Count','Delay (min)','Duration (min)']):
  ax.plot(u,v,lw=.9,color=blue);ax.set_ylabel(l)
 axs[0].set_title('Fictional record '+str(z['id'][i]));axs[-1].set_xlabel('Day');save(f,'02_signals')
 f,axs=plt.subplots(2,1,figsize=(7,3.4),sharex=True,layout='constrained')
 for ax in axs:
  for mask,c,l in [(d,teal,'Routine shift'),(y,red,'Injection')]:ax.fill_between(u,0,1,where=mask,transform=ax.get_xaxis_transform(),step='mid',color=c,alpha=.20,label=l)
 axs[0].plot(u,np.log1p(x.astype(float)),color=blue,lw=1);axs[0].set_ylabel('log(1 + count)');axs[0].legend(ncol=2,loc='upper left',bbox_to_anchor=(0,1.35))
 scores=np.load(R/'Coherent_7_test.npy')[i];th=pd.read_csv(L/'Coherent.csv').iloc[0].threshold
 axs[1].plot(u,scores,color=blue,lw=1);axs[1].axhline(th,color=red,ls='--');axs[1].set(xlabel='Day',ylabel='Logit, seed 7');save(f,'03_shift')
 f,axs=plt.subplots(1,2,figsize=(7,2.65),layout='constrained');a=transform(x);a-=a.mean()
 axs[0].plot(np.fft.rfftfreq(len(a),1/12),abs(np.fft.rfft(a))/len(a),lw=.9,color=blue);axs[0].set(xlabel='Cycles per day',ylabel='DFT magnitude / 336',title='A   Full record')
 freq,t,h=stft(a,fs=12,nperseg=48,noverlap=47,nfft=96);im=axs[1].pcolormesh(t,freq,20*np.log10(abs(h)+1e-5),cmap='magma',vmin=-42,vmax=0,shading='auto',rasterized=True);axs[1].set(xlabel='Day',ylabel='Cycles per day',title='B   Hann STFT');f.colorbar(im,ax=axs[1],label='dB');save(f,'04_spectrum')
 q=pd.read_csv(O/'All_Runs.csv');v=q.query("condition=='test'")
 for keys,filename in [(['Coherent','Time20','SCNet2','SCNet3','CNN','LSTM','StatFFT','SR','IForest','Logistic','Autoencoder','SingleEMA','DualEMA'],'05_baselines'),(['Coherent','Span48','Time20','Matched','Moments48','SCNet4','NoFFT','NoClock','Short','Long','Span24'],'07_ablations')]:
  f,ax=sub(6.7,3.6);g=v.groupby('model').ap.agg(['mean','std']).loc[keys].sort_values('mean');ax.barh(g.index,g['mean'],color=[red if j=='Coherent' else blue for j in g.index],xerr=g['std'].fillna(0),error_kw={'lw':.9,'capsize':2},height=.68);ax.grid(axis='x',alpha=.25);ax.set_xlabel('Pooled average precision   ·   mean ± seed SD');ax.set_xlim(0,.70);save(f,filename)
 f,axs=plt.subplots(1,2,figsize=(7,3.1),layout='constrained')
 for n,c in zip(chosen,colors):
  s=np.load(R/f'{n}_7_test.npy').ravel();truth=z['y'].ravel();a,b,_=roc_curve(truth,s);p,r,_=precision_recall_curve(truth,s)
  axs[0].plot(a,b,label=n,color=c,lw=1.2);axs[1].plot(r[::10],p[::10],color=c,lw=1.2)
 axs[0].set(xlabel='False positive rate',ylabel='True positive rate',title='A   ROC, seed 7');axs[0].legend(loc='lower right')
 axs[1].set(xlabel='Recall',ylabel='Precision',title='B   Precision–recall, seed 7');axs[1].axhline(truth.mean(),ls=':',color=grey);save(f,'06_curves')
 f,axs=plt.subplots(1,2,figsize=(7,3),layout='constrained')
 for n,c in zip(['Coherent','Time20','SingleEMA','CNN'],colors):
  for ax,m in zip(axs,['ap','drift_fpr']):
   g=q[q.model==n].groupby('condition')[m].agg(['mean','std']).loc[['test','noise0.2','noise0.5','noise0.8']]
   ax.errorbar([0,.2,.5,.8],g['mean'],yerr=g['std'],marker='o',ms=3,color=c,label=n,capsize=2);ax.set(xlabel='Added log-count noise SD',ylabel='AP' if m=='ap' else 'Drift FPR')
 axs[0].legend();save(f,'08_noise')
 f,ax=sub(6.6,3.15);g=pd.read_csv(O/'bin_analysis.csv')
 for n,c in zip(chosen,colors):
  a=g.query("condition=='test' and model==@n").groupby('bin').event_recall.agg(['mean','std']).loc[['1','2-6','7-24','25-60']];ax.errorbar(a.index,a['mean'],yerr=a['std'],label=n,color=c,marker='o',ms=4,capsize=2)
 ax.set(xlabel='Injected duration (two-hour bins)',ylabel='Mean fraction of event detected',ylim=(0,1));ax.legend(ncol=2);save(f,'09_duration')
 f,ax=sub(6.7,3.1);cost=pd.read_csv(O/'Computational_Complexity.csv').groupby('model').ms_per_record.mean().loc[['Time20','Coherent','SCNet2','SCNet3','CNN','SingleEMA','LSTM','Autoencoder']].sort_values()
 ax.barh(cost.index,cost,color=[red if n=='Coherent' else blue for n in cost.index]);ax.set_xlabel('Batch inference including features (ms per record, CPU)');save(f,'10_cost')
if __name__=='__main__':main()
