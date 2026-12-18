"""Fixed decision on mask geometry. Chosen after looking at development and
shift, then run against three additional remasks. Unchanged for lakes, blobs
and cutoff. All tests use visible data. An aggregate on unaffected kinds is
computed only for the development and shift studies."""
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from scipy.special import expit
import json,sys,zlib,shutil
from common import DATASETS,load
from validate import donor_masks
from blend5 import rehearsal_arrays, extra_mask, apply, ev
use={'scan_lines','random_lines','dropped_pixels'}
seeds=[40217,51139,63187]
base,weights,remask,dest=map(Path,sys.argv[1:5])
source=base/'blend_v6_pooled3_eval1000'
def predict(P,names,b,d,r,rec,linear):
    m,s=apply(rec['v6'],names,P,b,d,r)
    x=np.column_stack([np.arcsinh((P-m[:,None])/s[:,None]),np.log1p(d),
       np.log1p(r),np.log(s),np.log1p(np.std(P,axis=1)/s)])
    with np.load(weights/(rec['id']+('_linear' if linear else '')+'.npz')) as z:
        xi=((x-z['loc'])/z['scale']).clip(-4,4)
        h=xi
        if not linear:
            a=xi@z['W']+z['c'];h=a*expit(a)
        a,v=.5*np.tanh(h@z['V']+z['b2']).T
        return m,s,m+s*a,s*np.exp(v)*float(z['k'])
def one(item):
    ds,sid,k,x,M,coef=item
    rec=json.loads((source/(sid+'.json')).read_bytes())
    if k not in use:
        for end in ('_mean.npy','_std.npy'):
            shutil.copyfile(source/(sid+end),dest/'maps'/(sid+end))
        return []
    with np.load(remask/(sid+'_predict.npz')) as z:
        _,_,m,s=predict(z['P'],z['names'],z['base'],z['d'],z['r'],rec,False)
        mean=x.astype('f4').copy();mean[M]=m
        std=np.zeros_like(mean);std[M]=s
        assert np.isfinite(mean).all() and np.isfinite(std).all() and (std[M]>0).all()
        np.save(dest/'maps'/(sid+'_mean.npy'),mean)
        np.save(dest/'maps'/(sid+'_std.npy'),std)
    rows=[]
    for seed in seeds:
        rng=np.random.default_rng(zlib.crc32(sid.encode())+seed)
        E=extra_mask(k,M,rng,donors)
        B=rehearsal_arrays(x,M,k,E,coef,None)
        evals=~B['cal']
        P,b,d,r,y=[B[key][evals] for key in ('P','base','d','r','y')]
        score=dict(ds=ds,id=sid,kind=k,seed=seed,n=len(y))
        for tag in ('linear','neural'):
            m,s,m2,s2=predict(P,B['names'],b,d,r,rec,tag=='linear')
            R=float(np.ptp(x[~M]))
            score['base']=ev(m,s,y,R);score[tag]=ev(m2,s2,y,R)
        rows.append(score)
    (dest/'audit'/(sid+'.json')).write_text(json.dumps(rows,indent=2))
    return rows
if __name__=='__main__':
    for d in ('audit','maps'):(dest/d).mkdir(exist_ok=True,parents=True)
    coefs=json.loads((base/'model.json').read_bytes())['coefs']
    items=[];donors=donor_masks()
    for ds in DATASETS:
        data,man=load(ds)
        for sid,v in sorted(data.items()):
            k=man[sid]['mask_kind']
            items.append((ds,sid,k,v['masked'],v['mask'],coefs[k]))
    rows=[]
    with Pool(3) as pool:
        for i,res in enumerate(pool.imap_unordered(one,items)):
            rows.extend(res)
            if i%10==0:print(i,flush=True)
    def summarize(take):
        return {tag:{q:float(np.mean([np.mean([u[tag][q] for u in take if u['kind']==k]) for k in sorted(set(u['kind'] for u in take))])) for q in ('calib','nmae','crps','cov90')} for tag in ['base','neural','linear']}
    out={'seeds':seeds,'kinds':sorted(use),'images':len(rows)//3,'each_seed':{s:summarize([u for u in rows if u['seed']==s]) for s in seeds},
         'each_kind':{k:summarize([u for u in rows if u['kind']==k]) for k in use},'all':summarize(rows)}
    assert len(list((dest/'maps').glob('*.npy')))==244
    (dest/'metrics.json').write_text(json.dumps(out,indent=2))
    print(out,flush=True)
