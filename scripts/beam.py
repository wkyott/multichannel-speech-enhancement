import sys,csv,json
from pathlib import Path
import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"local/Chapter5_Code/src"))
from beamforming.core import chapter1_stft,multistft,steering,covariance,practical_frames,mvdr
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/'local/Chapter5_Code/src'))
root=base/'local/Chapter3_Code/data/processed'
(base/'build').mkdir(exist_ok=True); sid='mvp_0008'; meta=json.loads((root/f'{sid}.json').read_text(encoding='utf-8')); assert meta['split']=='val'
with np.load(root/f'{sid}.npz') as z: x=z['mixture'].copy(); n=z['total_noise'].copy()
st=chapter1_stft(base/'local/Chapter1_Code'); X,_=multistft(x,st); N,_=multistft(n,st); fs=16000; freq=np.fft.rfftfreq(512,1/fs); pos=(np.arange(6)-2.5)*.025; c=343; ids,threshold,fallback=practical_frames(X[(freq>=300)&(freq<=6800)]); Rpr=covariance(X,ids); Ror=covariance(N,np.arange(N.shape[1])); angles=np.linspace(-90,90,721); fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
for ax,f in zip(axes,[1000,3000]):
 idx=int(np.argmin(abs(freq-f))); a=steering([freq[idx]],0,pos,c); wp,*_=mvdr(Rpr[idx:idx+1],a,.1); wo,*_=mvdr(Ror[idx:idx+1],a,.1)
 for name,w in [('DAS',a[0]/6),('MVDR oracle covariance',wo[0]),('MVDR practical covariance',wp[0])]:
  vals=np.array([abs(np.vdot(w,steering([freq[idx]],angle,pos,c)[0])) for angle in angles]); ax.plot(angles,20*np.log10(np.maximum(vals,1e-5)),label=name)
 ax.axvline(0,ls='--',color='black',alpha=.5); ax.axvline(50,ls=':',color='red',alpha=.7); ax.set(title=f'{freq[idx]:.0f} Hz, steer 0°',xlabel='Incident angle (deg)',ylabel='Response (dB; 0° unity)',ylim=(-60,15)); ax.grid(); ax.legend(fontsize=7)
fig.suptitle(f'Validation {sid}, RT60={meta["rt60_target"]}s, SNR={meta["snr_target_db"]}dB; fs=16kHz, d=.025m, loading=.1'); fig.savefig(base/'build/beam.png',dpi=150); plt.close(fig)
print('Validation-derived beam pattern',sid,'practical frames',len(ids),'fallback',fallback)
