import csv,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from drone_nav.pilot import MujocoPilot
from drone_nav.planning import AStar3D,RRT3D,RRTStar3D,PPOGuidedRRTStar,CollisionWorld,Obstacle
from drone_nav.scenario import moving_obstacle_position
from drone_nav.numpy_rl import DQN,PPO
START=np.array([-4.,-3.,1.3]);GOAL=np.array([4.2,3.9,1.8]); seeds=tuple(range(1,11))
dqn=DQN.load(ROOT/'models/dqn_seed_44.npz');ppo=PPO.load(ROOT/'models/ppo_seed_44.npz');rows=[]
for seed in seeds:
 c=moving_obstacle_position(0,seed); world=CollisionWorld([Obstacle((0,.2,1.45),.42,1.45),Obstacle((-2,2.7,1.15),.48,1.15),Obstacle(c,.38),Obstacle(moving_obstacle_position(0,seed,1),.34)])
 methods=[('A*',lambda:AStar3D(world)),('RRT',lambda:RRT3D(world,seed=seed)),('RRT*',lambda:RRTStar3D(world,seed=seed)),('PPO-guided RRT*',lambda:PPOGuidedRRTStar(world,ppo,seed=seed,iterations=1200))]
 for name,maker in methods:
  planner=maker(); t=time.perf_counter(); route=planner.plan(START,GOAL); plan_s=time.perf_counter()-t; sim=MujocoPilot(seed,True)
  if route:sim.set_route(route)
  result,_=sim.run(steps=1600,render=False); rows.append({'algorithm':name,**result,'planning_time_s':plan_s,'route_valid':bool(route) and all(world.edge_free(a,b) for a,b in zip(route,route[1:]))});print(rows[-1])
 for name,agent,kind in [('DQN',dqn,'dqn'),('PPO',ppo,'ppo')]:
  sim=MujocoPilot(seed,True);sim.set_policy(agent,kind);result,_=sim.run(steps=1600,render=False);rows.append({'algorithm':name,**result,'planning_time_s':0.0,'route_valid':'n/a'});print(rows[-1])
out=ROOT/'results/six_method_benchmark.csv'
with out.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
