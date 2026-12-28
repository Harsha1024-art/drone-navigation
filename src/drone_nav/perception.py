"""MuJoCo ray LiDAR, segmentation-camera detections, simulation sensor association, and tracking."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import mujoco

@dataclass
class LidarFrame:
    ranges: np.ndarray
    geom_ids: np.ndarray
    points: np.ndarray

class LidarPerception:
    def __init__(self,model,vehicle_body,azimuths=48,elevations=(-.48,0,.48),max_range=5.):
        self.model=model; self.vehicle_body=vehicle_body; self.max_range=max_range
        self.directions=np.asarray([[math.cos(e)*math.cos(a),math.cos(e)*math.sin(a),math.sin(e)] for a in np.linspace(-math.pi,math.pi,azimuths,endpoint=False) for e in elevations])
    def scan(self,data):
        origin=data.xpos[self.vehicle_body].copy(); ranges=[]; gids=[]; points=[]
        for ray in self.directions:
            gid=np.array([-1],np.int32); dist=mujoco.mj_ray(self.model,data,origin,ray,None,1,self.vehicle_body,gid)
            if dist<0: ranges.append(self.max_range); gids.append(-1); points.append(origin+ray*self.max_range)
            else:
                dist=min(float(dist),self.max_range); ranges.append(dist); gids.append(int(gid[0])); points.append(origin+ray*dist)
        return LidarFrame(np.asarray(ranges),np.asarray(gids),np.asarray(points))

class SegmentationCamera:
    """RGB camera plus per-geom masks from MuJoCo's rendered semantic segmentation."""
    def __init__(self,model,camera_name='overview',width=640,height=480):
        self.model=model; self.camera_name=camera_name; self.renderer=mujoco.Renderer(model,height=height,width=width); self.renderer.enable_segmentation_rendering()
    def detect(self,data,min_pixels=3):
        self.renderer.update_scene(data,camera=self.camera_name); seg=self.renderer.render(); ids=seg[...,0]; types=seg[...,1]
        geom_type=int(mujoco.mjtObj.mjOBJ_GEOM); result={}
        for gid in np.unique(ids[(types==geom_type)&(ids>=0)]):
            yy,xx=np.where((ids==gid)&(types==geom_type))
            if len(xx)>=min_pixels: result[int(gid)]={'pixel_xy':(float(xx.mean()),float(yy.mean())),'pixels':int(len(xx))}
        self.renderer.disable_segmentation_rendering(); self.renderer.update_scene(data,camera=self.camera_name); rgb=self.renderer.render(); self.renderer.enable_segmentation_rendering()
        return result,rgb
    def close(self):self.renderer.close()

class SensorAssociator:
    def __init__(self,model):self.model=model
    def fuse(self,lidar:LidarFrame,camera_detections):
        fused=[]
        for gid in np.unique(lidar.geom_ids[lidar.geom_ids>=0]):
            mask=lidar.geom_ids==gid; body=int(self.model.geom_bodyid[gid]); hit={'geom_id':int(gid),'body_id':body,'lidar_point':lidar.points[mask].mean(axis=0),'lidar_returns':int(mask.sum())}
            cam=camera_detections.get(int(gid)); hit['camera_pixel']=cam['pixel_xy'] if cam else None; hit['camera_pixels']=cam['pixels'] if cam else 0; hit['camera_lidar_associated']=cam is not None
            fused.append(hit)
        return fused

class ConstantVelocityTracker:
    def __init__(self,alpha=.65,beta=.18):self.alpha=alpha;self.beta=beta;self.tracks={}
    def update(self,detections,time_s):
        for d in detections:
            key=d['body_id']; z=np.asarray(d['lidar_point'],float)
            if key not in self.tracks:self.tracks[key]={'position':z,'velocity':np.zeros(3),'time':float(time_s)}; continue
            tr=self.tracks[key]; dt=max(1e-3,float(time_s)-tr['time']); predicted=tr['position']+tr['velocity']*dt; residual=z-predicted
            tr['position']=predicted+self.alpha*residual; tr['velocity']=tr['velocity']+self.beta*residual/dt; tr['time']=float(time_s)
        return self.tracks
    def predict(self,key,horizon_s):
        tr=self.tracks[key]; return tr['position']+tr['velocity']*horizon_s

class SafetySupervisor:
    """Short-horizon hold gate for predicted track conflicts."""
    def __init__(self,clearance=.65,horizon_s=.7):self.clearance=clearance;self.horizon_s=horizon_s
    def should_hold(self,position,velocity,tracks):
        p=np.asarray(position,float); v=np.asarray(velocity,float); future=p+v*self.horizon_s
        for tr in tracks.values():
            q=np.asarray(tr['position'])+np.asarray(tr['velocity'])*self.horizon_s
            if np.linalg.norm(future-q)<self.clearance:return True
        return False
