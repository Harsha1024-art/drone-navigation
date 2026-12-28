import csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from drone_nav.pilot import MujocoPilot
rows=[]
for seed in (1,7,19):
 for fresh in (True,False):
  result,_=MujocoPilot(seed,fresh).run(steps=2600,render=False)
  rows.append(result)
  print(json.dumps(result))
path=ROOT/"results/pilot_matrix.csv"
with path.open("w",newline="") as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
(ROOT/"results/pilot_matrix.json").write_text(json.dumps(rows,indent=2)+"\n")
