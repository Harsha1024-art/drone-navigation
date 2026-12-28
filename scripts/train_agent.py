import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from drone_nav.rl_env import MujocoNavigationEnv
from drone_nav.numpy_rl import DQN,PPO

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('algorithm',choices=['dqn','ppo']); ap.add_argument('--steps',type=int,default=12000); ap.add_argument('--seed',type=int,default=11); ap.add_argument('--disable-fresh-check',action='store_true'); ap.add_argument('--alignment-reward',type=float,default=.25); a=ap.parse_args()
 env=MujocoNavigationEnv(seed=a.seed,fresh_check=not a.disable_fresh_check,alignment_reward=a.alignment_reward); obs,_=env.reset(seed=a.seed); agent=(DQN(33,6,a.seed) if a.algorithm=='dqn' else PPO(33,6,a.seed)); ep_return=0.; returns=[]; success_count=0
 if a.algorithm=='dqn':
  for t in range(a.steps):
   eps=max(.05,1.-t/(a.steps*.65)); act=agent.act(obs,eps); nxt,r,term,trunc,info=env.step(act); agent.add(obs,act,r,nxt,term or trunc); obs=nxt; ep_return+=r
   if agent.count>512 and t%4==0: agent.update()
   if t%500==0:agent.sync()
   if term or trunc: returns.append(ep_return); success_count+=int(info.get('success',False)); ep_return=0.; obs,_=env.reset()
 else:
  gamma=.99; lam=.95; t=0
  while t<a.steps:
   states=[]; acts=[]; oldp=[]; rewards=[]; dones=[]; vals=[]
   for _ in range(min(1024,a.steps-t)):
    prob=agent.probs(obs[None,:])[0]; act=int(agent.rng.choice(6,p=prob)); val=agent.critic.forward(obs[None,:])[0][0,0]; nxt,r,term,trunc,info=env.step(act)
    states.append(obs); acts.append(act); oldp.append(prob[act]); rewards.append(r); dones.append(term or trunc); vals.append(val); obs=nxt; ep_return+=r; t+=1
    if term or trunc: returns.append(ep_return); success_count+=int(info.get('success',False)); ep_return=0.; obs,_=env.reset()
   last=agent.critic.forward(obs[None,:])[0][0,0]; adv=np.zeros(len(rewards)); gae=0.
   for i in reversed(range(len(rewards))):
    nv=last if i==len(rewards)-1 else vals[i+1]; mask=1.-float(dones[i]); gae=rewards[i]+gamma*nv*mask-vals[i]+gamma*lam*mask*gae; adv[i]=gae
   agent.update(states,acts,oldp,adv,adv+vals)
 path=ROOT/'models'/f'{a.algorithm}_seed_{a.seed}.npz'; path.parent.mkdir(exist_ok=True); agent.save(path); env.close()
 print(json.dumps({'algorithm':a.algorithm,'seed':a.seed,'timesteps':a.steps,'alignment_reward':a.alignment_reward,'episodes':len(returns),'training_goal_reaches':success_count,'mean_episode_return':float(np.mean(returns)) if returns else None,'model':str(path)}))
if __name__=='__main__':main()
