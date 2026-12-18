"""CPU-only per-image neural residuals. Run after bash run.sh, in a fresh output directory."""
from pathlib import Path
import os, json, sys, argparse
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
import numpy as np
from scipy.special import erf,expit
ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('data',type=Path)
parser.add_argument('--root',type=Path,default=ROOT)
parser.add_argument('--results',type=Path)
parser.add_argument('--output',type=Path,default=ROOT/'adapter_results')
parser.add_argument('--seed',type=int,default=1703)
parser.add_argument('--fresh',type=Path)
args=parser.parse_args()
sys.path.insert(0,str(args.root/'src'))
from blend5 import apply,ev
from common import KINDS
results=args.results or args.root/'results'
args.output.mkdir(exist_ok=True,parents=True)
records=[json.loads(f.read_bytes()) for f in sorted((results/'blend_v6_pooled3_eval1000').glob('*.json'))]
assert len(records)==122
def batch(row,train):
    seeds=([0,1,2] if train else [1000]) if row['kind']!='cutoff' else [0]
    data=[]
    for seed in seeds:
        file=results/'blend6_cache'/f"{row['id']}_s{seed}.npz"
        if args.fresh and not train:file=args.fresh/f"{row['id']}_s2417.npz"
        with np.load(file) as z:
            idx=z['cal']==train
            P,b,d,r,y=[z[c][idx] for c in ('P','base','d','r','y')]
            m,s=apply(row['v6'],z['names'],P,b,d,r)
            # Invariant to changes of intensity units or a global offset.
            x=np.column_stack([np.arcsinh((P-m[:,None])/s[:,None]),np.log1p(d),
                               np.log1p(r),np.log(s),np.log1p(np.std(P,axis=1)/s)])
            data.append((x,m,s,y))
    return [np.concatenate(a) for a in zip(*data)]
from layers import fit as layerfit
def fit(train,linear):
    return layerfit(train,linear,args.seed)
rows=[]
ranges={}
for ds in sorted({r['ds'] for r in records}):
    with np.load(args.data/f'{ds}.npz') as z:
        for row in records:
            if row['ds']==ds:
                sid=row['id'];ranges[sid]=np.ptp(z[sid+'__masked'][~z[sid+'__mask'].astype(bool)])
for i,row in enumerate(records):
    sid=row['id'];R=ranges[sid]
    tr=batch(row,True)
    fitted=[fit(tr,t) for t in (True,False)]
    x,m,s,y=batch(row,False)
    rec={k:row[k] for k in ['id','kind','ds']}
    rec['base']=ev(m,s,y,R)
    for tag,(predict,k,state) in zip(['linear','neural'],fitted):
        a,b=predict(x)
        rec[tag]=ev(m+s*a,s*b*k,y,R)
        if tag=='neural':
            rec['mean_only']=ev(m+s*a,s,y,R)
            rec['spread_only']=ev(m,s*b*k,y,R)
            np.savez_compressed(args.output/f'{sid}.npz',**state)
        else:
            np.savez_compressed(args.output/f'{sid}_linear.npz',**state)
    # One fixed hybrid: nonlinear mean, linear scale; match four interval levels.
    from scipy.stats import norm
    at,_=fitted[1][0](tr[0]);_,bt=fitted[0][0](tr[0])
    zt=np.abs(((tr[3]-tr[1])/tr[2]-at)/bt)
    ps=np.array([.5,.8,.9,.95])
    kh=float(np.median(np.quantile(zt,ps)/norm.ppf(.5+.5*ps)))
    _,bl=fitted[0][0](x)
    rec['hybrid']=ev(m+s*a,s*bl*kh,y,R)
    rec['kh']=kh
    if args.fresh:
        with np.load(args.fresh/f'{sid}_predict.npz') as z:
            P,b,d,r=[z[k] for k in ('P','base','d','r')]
            mf,sf=apply(row['v6'],z['names'],P,b,d,r)
            xf=np.column_stack([np.arcsinh((P-mf[:,None])/sf[:,None]),np.log1p(d),
                               np.log1p(r),np.log(sf),np.log1p(np.std(P,axis=1)/sf)])
        al,bl=fitted[0][0](xf)
        an,bn=fitted[1][0](xf)
        with np.load(args.data/f"{row['ds']}.npz") as z:
            mask=z[sid+'__mask'].astype(bool)
            obs=z[sid+'__masked']
        for tag,shift,factor in [('linear',al,bl*fitted[0][1]),('hybrid',an,bl*kh)]:
            dest=args.output/tag;dest.mkdir(exist_ok=True)
            mm=obs.astype('f4').copy();ss=np.zeros(mask.shape,'f4')
            mm[mask]=mf+sf*shift;ss[mask]=sf*factor
            assert np.isfinite(mm).all() and np.isfinite(ss).all() and (ss[mask]>0).all()
            np.save(dest/f'{sid}_mean.npy',mm); np.save(dest/f'{sid}_std.npy',ss)
    rows.append(rec)
    if i%20==0:print(i,sid,flush=True)
def average(rr,tag,met):
    return float(np.mean([np.mean([r[tag][met] for r in rr if r['kind']==k]) for k in KINDS if any(r['kind']==k for r in rr)]))
def summary(rr):
    return {t:{m:average(rr,t,m) for m in ['nmae','crps','calib','cov90','corr']} for t in ['base','linear','neural','mean_only','spread_only','hybrid']}
print(json.dumps(summary(rows),indent=2))
(args.output/'data.json').write_text(json.dumps(dict(metrics=summary(rows),by_mask={k:summary([r for r in rows if r['kind']==k]) for k in KINDS},images=rows),indent=2))
