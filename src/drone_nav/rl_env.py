from __future__ import annotations
import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco
from .pilot import ROOT
from .scenario import moving_obstacle_position
from .perception import ConstantVelocityTracker,SafetySupervisor

class MujocoNavigationEnv(gym.Env):
    """Discrete velocity-direction control over the same 3D MuJoCo scene."""
    metadata={"render_modes":["rgb_array"],"render_fps":30}
    ACTIONS=np.asarray([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]],dtype=np.float64)
    def __init__(self,seed=0,fresh_check=True,max_episode_steps=1600,render_mode=None,alignment_reward=.25,scenario_family=0):
        super().__init__(); self.model=mujoco.MjModel.from_xml_path(str(ROOT/'models/uav_scene.xml')); self.data=mujoco.MjData(self.model)
        self.uav=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,'uav'); mid=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,'moving_obstacle'); mid2=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,'moving_obstacle_b'); self.mocap=int(self.model.body_mocapid[mid]); self.mocap2=int(self.model.body_mocapid[mid2]); self.moving_body=mid; self.moving_body2=mid2; self.moving_geom=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_GEOM,'moving_body'); self.moving_geom2=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_GEOM,'moving_body_b'); self.mass=float(self.model.body_mass[self.uav])
        self.goal=np.array([4.2,3.9,1.8]); self.alignment_reward=float(alignment_reward); self.fresh_check=fresh_check; self.tracker=ConstantVelocityTracker(); self.safety=SafetySupervisor(); self.max_episode_steps=max_episode_steps; self.render_mode=render_mode; self.seed_value=seed; self.scenario_family=int(scenario_family)
        self.action_space=spaces.Discrete(6); self.observation_space=spaces.Box(-np.inf,np.inf,(33,),dtype=np.float32); self.renderer=None; self.steps=0; self.prev_dist=0
        self.rays=np.asarray([[math.cos(e)*math.cos(a),math.cos(e)*math.sin(a),math.sin(e)] for a in np.linspace(-math.pi,math.pi,24,endpoint=False) for e in (-.42,0,.42)])
    def _scan(self):
        vals=[]; gids=[]
        for d in self.rays:
            gid=np.array([-1],np.int32); r=mujoco.mj_ray(self.model,self.data,self.data.xpos[self.uav].copy(),d,None,1,self.uav,gid); vals.append(5. if r<0 else min(5.,float(r))); gids.append(-1 if r<0 else int(gid[0]))
        return np.asarray(vals),np.asarray(gids)
    def _obs(self):
        p=self.data.xpos[self.uav].copy(); v=self.data.qvel[:3].copy(); delta=(self.goal-p)/10.; ds=self._scan()[0]/5.
        # Twelve evenly spaced sectors provide a compact, repeatable LiDAR observation.
        return np.r_[p/6.,v/2.,delta,ds.reshape(24,3).min(axis=1)].astype(np.float32)
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed); self.data=mujoco.MjData(self.model); self.data.qpos[:3]=[-4,-3,1.3]; self.data.qpos[3:7]=[1,0,0,0]
        if seed is not None: self.seed_value=int(seed)
        self.data.mocap_pos[self.mocap]=moving_obstacle_position(0,self.seed_value,0,self.scenario_family); self.data.mocap_pos[self.mocap2]=moving_obstacle_position(0,self.seed_value,1,self.scenario_family); mujoco.mj_forward(self.model,self.data)
        self.steps=0; self.tracker=ConstantVelocityTracker(); self.prev_dist=float(np.linalg.norm(self.goal-self.data.xpos[self.uav])); return self._obs(),{"seed":self.seed_value}
    def step(self,action):
        self.steps+=1; t=self.data.time; self.data.mocap_pos[self.mocap]=moving_obstacle_position(t,self.seed_value,0,self.scenario_family); self.data.mocap_pos[self.mocap2]=moving_obstacle_position(t,self.seed_value,1,self.scenario_family); mujoco.mj_forward(self.model,self.data)
        ranges,gids=self._scan(); direction=self.ACTIONS[int(action)].copy()
        for moving_geom,moving_body in ((self.moving_geom,self.moving_body),(self.moving_geom2,self.moving_body2)):
            hits=np.where(gids==moving_geom)[0]
            if len(hits):
                points=self.data.xpos[self.uav]+self.rays[hits]*ranges[hits,None]; self.tracker.update([{'body_id':moving_body,'lidar_point':points.mean(axis=0)}],t)
        if self.fresh_check and np.any(ranges<.8):
            away=-self.rays[ranges<.8].mean(axis=0)
            if np.linalg.norm(away)>1e-6: direction=.3*direction+.9*away/np.linalg.norm(away)
        direction/=np.linalg.norm(direction)+1e-9; p=self.data.xpos[self.uav].copy(); vel=self.data.qvel[:3].copy(); target_vel=1.15*direction
        safety_hold=self.fresh_check and self.safety.should_hold(p,target_vel,self.tracker.tracks)
        if safety_hold: target_vel=np.zeros(3)
        self.data.xfrc_applied[self.uav,:3]=3.2*(target_vel-vel)+np.array([0,0,9.81*self.mass]); mujoco.mj_step(self.model,self.data); p=self.data.xpos[self.uav].copy()
        dist=float(np.linalg.norm(self.goal-p)); contacts=bool(self.data.ncon); success=dist<.38; fallen=(p[2]<.22 or not np.isfinite(p).all()); terminated=success or fallen
        reward=6.*(self.prev_dist-dist)+self.alignment_reward*float(np.dot(direction,(self.goal-p)/(np.linalg.norm(self.goal-p)+1e-9)))-.01-.08*contacts+ (12. if success else 0.)-(8. if fallen else 0.); self.prev_dist=dist
        truncated=self.steps>=self.max_episode_steps
        return self._obs(),float(reward),terminated,truncated,{"success":success,"contacts":int(contacts),"distance_m":dist,"seed":self.seed_value,"safety_hold":bool(safety_hold)}
    def render(self):
        if self.renderer is None: self.renderer=mujoco.Renderer(self.model,height=480,width=640)
        self.renderer.update_scene(self.data,camera='overview'); return self.renderer.render()
    def close(self):
        if self.renderer is not None: self.renderer.close(); self.renderer=None
