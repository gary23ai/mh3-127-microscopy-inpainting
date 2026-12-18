"""Independent check of the adaptation step. Single shared remask per image with
a 16-column intervening gap and dataset-excluded variance coefficients. No
choice of method is made using any individual image's evaluation errors."""
import json,sys,zlib
import numpy as np
from pathlib import Path
from multiprocessing import Pool
from common import DATASETS,KINDS,load
from validate import donor_masks
from blend5 import fit5, apply, ev, extra_mask, rehearsal_arrays, U
from fit import CANDS
from layers import fit
base=Path(sys.argv[1]);dest=Path(sys.argv[2])
def coefficients():
    rows=[]
    for f in sorted((base/'cache').glob('*.npz')):
        with np.load(f,allow_pickle=False) as z:
            rows.append({k:(z[k].item() if z[k].ndim==0 else z[k]) for k in z.files})
    coeff={}
    for k in KINDS:
        group=[r for r in rows if r['kind']==k]
        for ds in DATASETS:
            sub=[r for r in group if r['ds']==ds]
            if not sub:continue
            chosen=min(CANDS,key=lambda c:np.mean([np.mean(abs(r['m_'+c]-r['truth']))/r['R'] for r in sub]))
            for r in sub:r['e']=r['m_'+chosen]-r['truth']
        for ds in DATASETS:
            coeff[ds,k]=U.fit_var([r for r in group if r['ds']!=ds])
    return coeff
def job(item):
    ds,sid,k,x,M,coef=item
    cache=dest/(sid+'.json')
    if cache.exists():return json.loads(cache.read_bytes())
    for n in range(50):
        seed=zlib.crc32(sid.encode())+52031+n
        E=extra_mask(k,M,np.random.default_rng(seed),donors)
        col=np.nonzero(E)[1];mid=(col%32>=8)&(col%32<24)
        tr=(col//32%2==0)&mid
        te=(col//32%2==1)&mid
        if min(tr.sum(),te.sum())>=25:break
    assert min(tr.sum(),te.sum())>=25,sid
    B=rehearsal_arrays(x,M,k,E,coef,None)
    B['cal']=tr
    p=fit5(B);names=B['names'];P,b,d,r,y=[B[a] for a in ['P','base','d','r','y']]
    m,s=apply(p,names,P,b,d,r)
    X=np.column_stack([np.arcsinh((P-m[:,None])/s[:,None]),np.log1p(d),
       np.log1p(r),np.log(s),np.log1p(np.std(P,axis=1)/s)])
    rec=dict(id=sid,ds=ds,kind=k,ntrain=int(tr.sum()),ntest=int(te.sum()),seed=seed)
    # Normalization range is a scoring scale only.
    R=float(np.ptp(x[~M]))
    rec['base']=ev(m[te],s[te],y[te],R)
    for tag in ['linear','neural']:
        predict,scale,state=fit((X[tr],m[tr],s[tr],y[tr]),tag=='linear')
        a,b=predict(X[te])
        rec[tag]=ev(m[te]+s[te]*a,s[te]*b*scale,y[te],R)
    cache.write_text(json.dumps(rec,indent=2));return rec
if __name__=='__main__':
    dest.mkdir(exist_ok=True,parents=True)
    donors=donor_masks()
    c=coefficients();items=[]
    for ds in DATASETS:
        data,man=load(ds)
        for sid,v in sorted(data.items()):
            k=man[sid]['mask_kind']
            items.append((ds,sid,k,v['masked'],v['mask'],c[ds,k]))
    rows=[]
    with Pool(3) as pool:
        for row in pool.imap_unordered(job,items):
            rows.append(row)
            if len(rows)%10==0:print(len(rows),row['id'],flush=True)
    stats={t:{a:float(np.mean([np.mean([r[t][a] for r in rows if r['kind']==k]) for k in KINDS]))
       for a in ['calib','nmae','crps','cov90']} for t in ['base','linear','neural']}
    print(stats,flush=True)
    (dest/'metrics.json').write_text(json.dumps(stats,indent=2))
