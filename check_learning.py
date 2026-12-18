"""Recompute reported learning comparisons without downloading the raw scans."""
import sys,csv,json
from pathlib import Path
from statistics import mean
K='1.27'
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'extension/evidence'
def table(f):
    with (root/f).open(encoding='utf8') as file:return list(csv.DictReader(file))
def data(f):return json.loads((root/f).read_bytes())
def t127():
    records=[json.loads(p.read_bytes()) for p in (root/'route/audit').glob('*.json')]
    assert len(records)==63 and all(len(x)==3 for x in records)
    rows=sum(records,[])
    for tag in ('base','linear','neural'):
        for m in ('calib','nmae','crps','cov90'):
            val=mean(mean(r[tag][m] for r in rows if r['kind']==k) for k in ('scan_lines','random_lines','dropped_pixels'))
            assert abs(val-data('route/metrics.json')['all'][tag][m])<1e-8
            print(tag,m,round(val,7))
if __name__=='__main__':t127()
