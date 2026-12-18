"""Fixed-model, within-class image resampling for the correction study."""
from pathlib import Path
import numpy as np
import sys,json
def contrast(group):
    kinds=['scan_lines','random_lines','dropped_pixels']
    metrics=['calib','crps','nmae']
    def mean_delta(key):
        return np.array([[np.mean([u['neural'][m]-u['base'][m] for u in v]) for m in metrics] for v in group if v[0]['kind']==key])
    mats=[mean_delta(k) for k in kinds]
    assert sum(map(len,mats))==63
    rng=np.random.default_rng(17227)
    boot=np.mean([a[rng.integers(0,len(a),size=(10000,len(a)))].mean(1) for a in mats],axis=0)
    return dict(columns=metrics,delta=np.mean([a.mean(0) for a in mats],axis=0).tolist(),
         lower=np.quantile(boot,.025,axis=0).tolist(),upper=np.quantile(boot,.975,axis=0).tolist(),
         improved=(np.vstack(mats)<0).sum(0).tolist())
if __name__=='__main__':
    b,r=map(Path,sys.argv[1:3])
    a=contrast([[json.loads(p.read_bytes())] for p in sorted(b.glob('*.json')) if p.name!='metrics.json'])
    c=contrast([json.loads(p.read_bytes()) for p in sorted((r/'audit').glob('*.json'))])
    print('buffered',a,'three masks',c)
    (r/'intervals.json').write_text(json.dumps(dict(buffered=a,remask=c),indent=2))
