"""Recalculate descriptive statistics from frozen tables. No model or waveform inference."""
from pathlib import Path
from statistics import fmean,median,stdev
from collections import defaultdict
from math import isfinite, isclose
import argparse,hashlib,csv,json,sys
ROOT=Path(__file__).resolve().parents[1]
M=('M3','DAS_Oracle_DOA','GCC_DAS','MVDR_Oracle_DOA_Practical','GCC_Practical_MVDR','CRN')
S,I,B='sisdr_db','sisdr_improvement_db','band_sisdr_improvement_db'
def need(condition,why):
    if not condition: raise ValueError(why)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def check(rows,angles):
    by=defaultdict(dict)
    for r in rows:
        key,m=r['sample_id'],r['method']
        need(key and m in M and m not in by[key],f'duplicate or invalid key: {key}/{m}')
        need(r['valid']=='True' and not r['failure'],f'failed row: {key}/{m}')
        z={k:float(r[k]) for k in (S,I,B,'rt60','snr','active_samples')}
        need(all(isfinite(x) for x in z.values()) and z['active_samples']>0,f'bad value: {key}')
        by[key][m]=z
    need(len(by)==30 and all(set(d)==set(M) for d in by.values()),'need 30 complete pairs x 6 methods')
    dmap={r['sample_id']:r for r in angles}
    need(len(angles)==len(dmap)==30 and set(dmap)==set(by),'direction ID mismatch')
    out=[]
    for key,d in sorted(by.items()):
        ref=d['M3']; a=dmap[key]; deg=float(a['gcc_theta_hat_deg'])
        need(-90<=deg<=90 and a['split']=='test' and a['gcc_valid']=='True',f'bad angle: {key}')
        need(float(a['rt60_target_s'])==ref['rt60'] and float(a['snr_target_db'])==ref['snr'],f'condition: {key}')
        need(abs(ref[B])<1e-8 and abs(ref[I])<1e-8,'nonzero M3')
        for m,z in d.items():
            need(all(z[k]==ref[k] for k in ('rt60','snr','active_samples')),f'unpaired: {key}')
            need(isclose(z[S]-ref[S],z[I],abs_tol=1e-8,rel_tol=0),f'wrong delta: {key}/{m}')
        out.append(dict(failed=[0 for _ in M],id=key,rt=ref['rt60'],snr=ref['snr'],angle=deg,
                        full=[d[m][I] for m in M],band=[d[m][B] for m in M],score=[d[m][S] for m in M]))
    return out
def summarize(samples):
    group=[]
    for field,levels in [('all',['all']),('rt',[.2,.4,.6]),('snr',[-5,0,5,10])]:
        for value in levels:
            sub=[r for r in samples if field=='all' or r[field]==value]
            for i,m in enumerate(M):
                v=[r['full'][i] for r in sub]
                group.append(dict(group=field,level=value,method=m,n=len(v),mean=fmean(v),median=median(v),
                   sd_sample=stdev(v),negative=sum(x<0 for x in v),positive=sum(x>0 for x in v),
                   minimum=min(v),maximum=max(v),band_mean=fmean(r['band'][i] for r in sub),
                   band_median=median(r['band'][i] for r in sub),band_sd_sample=stdev(r['band'][i] for r in sub),
                   band_negative=sum(r['band'][i]<0 for r in sub),band_positive=sum(r['band'][i]>0 for r in sub),failed=sum(x['failed'][i] for x in sub),
                   output_mean=fmean(r['score'][i] for r in sub)))
    return group
def pairs(samples):
    out=[]
    for level in ['all',.2,.4,.6]:
        sub=[r for r in samples if level=='all' or r['rt']==level]
        delta=[r['full'][3]-r['full'][4] for r in sub]
        out.append(dict(rt60=level,n=len(sub),gcc_deg=fmean(r['angle'] for r in sub),
            oracle_mvdr=fmean(r['full'][3] for r in sub),gcc_mvdr=fmean(r['full'][4] for r in sub),
            paired_gap=fmean(delta),median_gap=median(delta),positive_gap=sum(x>0 for x in delta),
            gcc_negative=sum(r['full'][4]<0 for r in sub)))
    return out
def save(p,rows):
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'build')
    args=parser.parse_args();d=ROOT/'data'
    data=check(load(d/'per_utterance.csv'),load(d/'directions.csv'))
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        digest,file=line.split('  ',1);need(sha(ROOT/file)==digest,'asset changed: '+file)
    g=summarize(data);p=pairs(data)
    dest=args.out.resolve()
    need(all(folder not in [dest,*dest.parents] for folder in [ROOT/x for x in ('data','audio','figures','scripts')]),'choose a separate output directory')
    dest.mkdir(exist_ok=True,parents=True)
    save(dest/'metrics.csv',g);save(dest/'direction_summary.csv',p)
    save(dest/'direction_pairs.csv',[dict(sample_id=x['id'],rt60=x['rt'],snr=x['snr'],angle=x['angle'],known=x['full'][3],gcc=x['full'][4],gap=x['full'][3]-x['full'][4]) for x in data])
    (dest/'records.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
    print('PASS: 180 rows, 30 paired IDs, 6 methods. Frozen table replay only.')
    for r in g[:6]:print(f"{r['method']:26s} {r['mean']:+.4f} dB | negative {r['negative']}/{r['n']}")
    print("MVDR known DOA minus GCC: %+.4f dB"%p[0]['paired_gap'])
if __name__=='__main__':main()
