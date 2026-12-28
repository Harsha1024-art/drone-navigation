import argparse,csv,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from drone_nav.rl_env import MujocoNavigationEnv
from drone_nav.numpy_rl import DQN,PPO
p=argparse.ArgumentParser(); p.add_argument('algorithm',choices=['dqn','ppo']); p.add_argument('--model',required=True); p.add_argument('--seeds',type=int,nargs='+',default=[1,7,19]); a=p.parse_args()
agent=(DQN.load(a.model) if a.algorithm=='dqn' else PPO.load(a.model)); rows=[]
for seed in a.seeds:
 env=MujocoNavigationEnv(seed=seed,fresh_check=True); obs,_=env.reset(seed=seed); ret=0; contacts=0; success=False; length=0; prev=env.data.xpos[env.uav].copy()
 for step in range(env.max_episode_steps):
  act=agent.act(obs,eps=0) if a.algorithm=='dqn' else agent.act(obs,deterministic=True)
  obs,r,term,trunc,info=env.step(act); ret+=r; contacts+=info['contacts']; success=info['success']; pos=env.data.xpos[env.uav].copy(); length+=np.linalg.norm(pos-prev); prev=pos
  if term or trunc:break
 row={'algorithm':a.algorithm,'seed':seed,'success':success,'steps':step+1,'return':ret,'contact_steps':contacts,'path_length_m':float(length),'final_distance_m':info['distance_m']}; rows.append(row); print(json.dumps(row)); env.close()
out=ROOT/'results'/f'{a.algorithm}_pilot_eval.csv'
with out.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
