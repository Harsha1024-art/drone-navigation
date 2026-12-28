import csv,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from drone_nav.planning import AStar3D,RRT3D,RRTStar3D,CollisionWorld,Obstacle
from drone_nav.scenario import moving_obstacle_position
start=np.array([-4.,-3.,1.3]); goal=np.array([4.2,3.9,1.8]); rows=[]
for cls in (AStar3D,RRT3D,RRTStar3D):
 for seed in (1,7,19):
  c=moving_obstacle_position(0,seed); world=CollisionWorld([Obstacle((0,.2,1.45),.42,1.45),Obstacle((-2,2.7,1.15),.48,1.15),Obstacle(c,.38),Obstacle(moving_obstacle_position(0,seed,1),.34)])
  planner=cls(world,seed=seed) if cls is not AStar3D else cls(world)
  t=time.perf_counter(); path=planner.plan(start,goal); elapsed=time.perf_counter()-t
  length=sum(np.linalg.norm(b-a) for a,b in zip(path,path[1:])) if path else float('nan')
  valid=bool(path) and all(world.edge_free(a,b) for a,b in zip(path,path[1:]))
  row={'algorithm':planner.name,'seed':seed,'success':bool(path),'valid':valid,'waypoints':len(path),'path_length_m':float(length),'planning_time_s':elapsed}
  rows.append(row); print(row)
with (ROOT/'results/classical_pilot.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
