import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
base=Path(__file__).resolve().parents[1]
dest=base/'build'
rows=list(csv.DictReader((dest/'direction_pairs.csv').open()))
fig,ax=plt.subplots(1,2,figsize=(12,5),layout='constrained')
a,b=ax
a.set(xlim=(0,6),ylim=(0,5),aspect='equal',xlabel='x (m)',ylabel='y (m)',title='ULA  /  6 mics, spacing 0.025 m, z = 1.2 m')
a.scatter(3+.025*(np.arange(6)-2.5),np.full(6,2.5),s=12,c='#152838')
for angle,color,label in [(0,'teal','Target 0°'),(50,'#c86220','Interference 50°')]:
 t=np.deg2rad(angle)
 x,y=3+2*np.sin(t),2.5+2*np.cos(t)
 a.plot([3,x],[2.5,y],color=color,marker='o')
 a.text(x,y+.15,label,ha='center',color=color)
a.text(3,2.1,'M1 ... M6  (+x)',ha='center')
for rt,color in zip([.2,.4,.6],['#bc471b','teal','#4363bd']):
 g=[q for q in rows if float(q['rt60'])==rt]
 b.scatter([float(q['angle']) for q in g],[float(q['gap']) for q in g],color=color,label=f'RT60 {rt} s',alpha=.8)
b.axhline(0,color='grey',lw=.8)
b.set(xlabel='GCC azimuth (degrees)',ylabel='SI-SDRi gap (dB)',title='MVDR  /  known 0° minus GCC, paired by utterance')
b.legend()
fig.suptitle('Internal test   /   30 utterances   /   16 kHz   /   practical covariance, loading 0.1')
fig.savefig(dest/'geometry_pairs.png',dpi=150)
