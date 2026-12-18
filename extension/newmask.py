"""Additional evaluation masks and final reconstructions using fixed team inputs."""
from pathlib import Path
from multiprocessing import Pool
import json,zlib,sys,os
import numpy as np
from blend5 import experts, features, hole_radius, rehearsal_arrays, extra_mask, U
from validate import donor_masks
from common import DATASETS,load
base=Path(sys.argv[1])
dest=Path(sys.argv[2])
recs=base/'blend_v6_pooled3_eval1000'
coefs=json.loads((base/'model.json').read_bytes())['coefs']
def run(item):
    sid,x,M,donors=item
    row=json.loads((recs/f'{sid}.json').read_bytes())
    kind=row['kind']
    coef=np.array(coefs[kind])
    rng=np.random.default_rng(zlib.crc32(sid.encode())+2417)
    E=extra_mask(kind,M,rng,donors)
    if kind=='cutoff':
        last=np.where(~M.all(1))[0].max()
        depth=int(.8*M.all(1).sum())
        E=np.zeros_like(M);E[last+1-depth:last+1]=True;E &= ~M
    R=rehearsal_arrays(x,M,kind,E,coef,None)
    assert (~R['cal']).sum()>=5,sid
    np.savez_compressed(dest/f'{sid}_s2417.npz',**R)
    x0=np.where(M,0,x)
    cand,cov=experts(x0,M,kind,None)
    ft=features(x0,M,cand['gp1.0'],cov)
    b=U.predict_std(coef,ft['d'],ft['vloc'],ft['s2'],ft['c0'],ft['g2'])
    r,d=hole_radius(M)
    np.savez_compressed(dest/f'{sid}_predict.npz',P=np.stack([cand[c][M] for c in R['names']],1),
                        names=R['names'],r=r[M],d=d[M],base=b[M])
    return sid
if __name__=='__main__':
    dest.mkdir(exist_ok=True,parents=True)
    donors=donor_masks()
    items=[]
    for ds in DATASETS:
        data,man=load(ds)
        for sid,v in sorted(data.items()):
            items.append((sid,v['masked'],v['mask'],donors))
    with Pool(3) as pool:
        for i,name in enumerate(pool.imap_unordered(run,items)):
            print(i,name,flush=True)
