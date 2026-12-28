import csv,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from drone_nav.planning import CollisionWorld,Obstacle,PPOGuidedRRTStar
from drone_nav.scenario import moving_obstacle_position
from drone_nav.numpy_rl import PPO
agent=PPO.load(ROOT/'models/ppo_seed_44.npz'); start=np.array([-4.,-3.,1.3]); goal=np.array([4.2,3.9,1.8]); rows=[]
for seed in (1,7,19):
 c=moving_obstacle_position(0,seed); world=CollisionWorld([Obstacle((0,.2,1.45),.42,1.45),Obstacle((-2,2.7,1.15),.48,1.15),Obstacle(c,.38),Obstacle(moving_obstacle_position(0,seed,1),.34)])
 planner=PPOGuidedRRTStar(world,agent,seed=seed,iterations=1200); t=time.perf_counter(); path=planner.plan(start,goal); dt=time.perf_counter()-t
 valid=bool(path) and all(world.edge_free(a,b) for a,b in zip(path,path[1:])); length=sum(np.linalg.norm(b-a) for a,b in zip(path,path[1:])) if path else float('nan')
 row={'algorithm':planner.name,'seed':seed,'success':bool(path),'valid':valid,'waypoints':len(path),'path_length_m':float(length),'planning_time_s':dt,'ppo_guidance_fraction':planner.guidance};rows.append(row);print(row)
with (ROOT/'results/hybrid_pilot.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
