"""Recalculate paper endpoints. Run with no arguments for the compact evidence or pass results."""
from pathlib import Path
from statistics import mean,median
from collections import defaultdict,Counter
import json,csv,sys,math
def read(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,rows):
 with p.open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def get(p):return json.loads(p.read_bytes())
def t127(o):
 key='ablation_v6_pooled3_eval1000.json';check=get(o/key)
 if o.name=='reference':rows=read(o/'images.csv')
 else:
  folder=o/'blend_v6_pooled3_eval1000';rows=[]
  for p in sorted(folder.glob('*.json')):
   rec=get(p)
   rows.append(dict(id=rec['id'],kind=rec['kind'],**{a+'_'+m:v for a,q in rec['heldout'].items() for m,v in q.items()}))
  write(o/'images.csv',rows)
 kinds=sorted({r['kind'] for r in rows});assert len(kinds)==6 and len(rows)==len({r['id'] for r in rows})==122
 for a in ('v4','v5','v6'):
  for m in ('calib','nmae','crps','cov90'):
   x=mean(mean(float(r[a+'_'+m]) for r in rows if r['kind']==k) for k in kinds)
   assert abs(x-check[a][m])<1e-6
   print(a,m,round(x,6))
if __name__=='__main__':
 t127(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'reference')
