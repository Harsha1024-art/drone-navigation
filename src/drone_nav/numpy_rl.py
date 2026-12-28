"""Small NumPy DQN and clipped-policy PPO implementations for local pilot training."""
from __future__ import annotations
import copy
import numpy as np

class MLP:
    def __init__(self,ni,no,rng,width=64):
        sizes=[ni,width,width,no]; self.W=[]; self.b=[]
        for a,b in zip(sizes,sizes[1:]): self.W.append(rng.normal(0,np.sqrt(2/a),(a,b))); self.b.append(np.zeros(b))
        self.mW=[np.zeros_like(x) for x in self.W]; self.vW=copy.deepcopy(self.mW); self.mb=[np.zeros_like(x) for x in self.b]; self.vb=copy.deepcopy(self.mb); self.t=0
    def forward(self,x):
        h=[np.asarray(x,dtype=np.float64)]
        for i,(w,b) in enumerate(zip(self.W,self.b)):
            z=h[-1]@w+b; h.append(np.maximum(z,0) if i<len(self.W)-1 else z)
        return h[-1],h
    def update(self,x,dout,cache,lr):
        self.t+=1; g=dout
        for i in reversed(range(len(self.W))):
            if i<len(self.W)-1: g=g*(cache[i+1]>0)
            dw=cache[i].T@g/len(cache[0]); db=g.mean(axis=0); g=g@self.W[i].T
            for param,grad,m,v in ((self.W,dw,self.mW,self.vW),(self.b,db,self.mb,self.vb)):
                m[i]=.9*m[i]+.1*grad; v[i]=.999*v[i]+.001*grad*grad
                mh=m[i]/(1-.9**self.t); vh=v[i]/(1-.999**self.t); param[i]-=lr*mh/(np.sqrt(vh)+1e-8)
    def copy_from(self,other):
        for a,b in zip(self.W,other.W): a[:]=b
        for a,b in zip(self.b,other.b): a[:]=b
    def save(self,path): np.savez(path,**{f'W{i}':w for i,w in enumerate(self.W)},**{f'b{i}':b for i,b in enumerate(self.b)})
    @classmethod
    def load(cls,path):
        z=np.load(path); obj=cls(z['W0'].shape[0],z[f'W{len([k for k in z if k.startswith("W")])-1}'].shape[-1],np.random.default_rng(0)); obj.W=[z[f'W{i}'] for i in range(len(obj.W))]; obj.b=[z[f'b{i}'] for i in range(len(obj.b))]; return obj

def softmax(x):
    q=x-np.max(x,axis=-1,keepdims=True); e=np.exp(q); return e/e.sum(axis=-1,keepdims=True)

class DQN:
    def __init__(self,nobs,nactions,seed=0,lr=5e-4):
        self.rng=np.random.default_rng(seed); self.net=MLP(nobs,nactions,self.rng); self.target=copy.deepcopy(self.net); self.lr=lr; self.n=nactions
        self.obs=np.zeros((50000,nobs)); self.actions=np.zeros(50000,int); self.rewards=np.zeros(50000); self.next=np.zeros((50000,nobs)); self.done=np.zeros(50000); self.count=0; self.at=0
    def act(self,o,eps=0):
        if self.rng.random()<eps:return int(self.rng.integers(self.n))
        return int(np.argmax(self.net.forward(o[None,:])[0][0]))
    def add(self,o,a,r,no,d):
        i=self.at; self.obs[i]=o; self.actions[i]=a; self.rewards[i]=r; self.next[i]=no; self.done[i]=d; self.at=(i+1)%len(self.rewards); self.count=min(self.count+1,len(self.rewards))
    def update(self,batch=64,gamma=.99,double=False):
        ix=self.rng.integers(self.count,size=batch); q,c=self.net.forward(self.obs[ix]); nq,_=self.target.forward(self.next[ix]); best=(self.net.forward(self.next[ix])[0] if double else nq).argmax(axis=1); y=self.rewards[ix]+gamma*(1-self.done[ix])*nq[np.arange(batch),best]; grad=np.zeros_like(q); err=q[np.arange(batch),self.actions[ix]]-y; grad[np.arange(batch),self.actions[ix]]=2*np.clip(err,-5,5)/batch; self.net.update(self.obs[ix],grad,c,self.lr)
    def sync(self):self.target.copy_from(self.net)
    def save(self,path):self.net.save(path)
    @classmethod
    def load(cls,path):
        net=MLP.load(path); obj=cls(net.W[0].shape[0],net.W[-1].shape[1]); obj.net=net; obj.target=copy.deepcopy(net); return obj

class PPO:
    def __init__(self,nobs,nactions,seed=0,lr=2e-4,clip=.2,width=64):
        self.rng=np.random.default_rng(seed); self.actor=MLP(nobs,nactions,self.rng,width); self.critic=MLP(nobs,1,self.rng,width); self.lr=lr; self.clip=clip
    def probs(self,obs):return softmax(self.actor.forward(obs)[0])
    def act(self,o,deterministic=False):
        p=self.probs(np.asarray(o)[None,:])[0]
        return int(np.argmax(p) if deterministic else self.rng.choice(len(p),p=p))
    def update(self,obs,acts,oldp,adv,returns,epochs=4,batch=64,entropy=0.):
        obs=np.asarray(obs); acts=np.asarray(acts); oldp=np.asarray(oldp); adv=np.asarray(adv); returns=np.asarray(returns); adv=(adv-adv.mean())/(adv.std()+1e-8)
        for _ in range(epochs):
            for ids in self.rng.permutation(len(obs)).reshape(-1)[:len(obs)//batch*batch].reshape(-1,batch):
                logits,cache=self.actor.forward(obs[ids]); p=softmax(logits); chosen=p[np.arange(batch),acts[ids]]; ratio=chosen/(oldp[ids]+1e-8); a=adv[ids]; active=((a>=0)&(ratio<1+self.clip))|((a<0)&(ratio>1-self.clip)); grad=p.copy(); grad[np.arange(batch),acts[ids]]-=1
                # Loss is -a*ratio, so d(loss)/d(logits) = a*ratio*(p-onehot). The first pilot had this sign
                # reversed, which trained the policy away from rewarded actions.
                grad*=(a*ratio*active)[:,None]
                if entropy: logp=np.log(p+1e-12); grad+=entropy*p*(logp-(p*logp).sum(axis=1,keepdims=True))
                self.actor.update(obs[ids],grad/batch,cache,self.lr)
                val,vc=self.critic.forward(obs[ids]); dv=2*(val[:,0]-returns[ids])[:,None]/batch; self.critic.update(obs[ids],dv,vc,self.lr)
    def save(self,path):
        np.savez(path,**{f'aW{i}':w for i,w in enumerate(self.actor.W)},**{f'ab{i}':b for i,b in enumerate(self.actor.b)},**{f'cW{i}':w for i,w in enumerate(self.critic.W)},**{f'cb{i}':b for i,b in enumerate(self.critic.b)})
    @classmethod
    def load(cls,path):
        z=np.load(path); n=len([k for k in z if k.startswith('aW')]); obj=cls(z['aW0'].shape[0],z[f'aW{n-1}'].shape[-1]); obj.actor.W=[z[f'aW{i}'] for i in range(n)]; obj.actor.b=[z[f'ab{i}'] for i in range(n)]; obj.critic.W=[z[f'cW{i}'] for i in range(n)]; obj.critic.b=[z[f'cb{i}'] for i in range(n)]; return obj
