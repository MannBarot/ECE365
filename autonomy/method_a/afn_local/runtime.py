"""Offline inference helpers; no simulator or controller dependency."""
from pathlib import Path
from collections import deque
import time
import numpy as np
import torch
from .network import Network
ROOT=Path(__file__).resolve().parents[1]
def device_for(name):
    if name=='auto':name='cuda' if torch.cuda.is_available() else 'cpu'
    dev=torch.device(name)
    if dev.type not in ('cpu','cuda'):raise ValueError('Use cpu or cuda')
    if dev.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    return dev
def sync(dev):
    if dev.type=='cuda':torch.cuda.synchronize(dev)
def observation(depth,goal,state):
    d=np.asarray(depth,np.float32);g=np.asarray(goal,np.float32);s=np.asarray(state,np.float32)
    if d.shape!=(3,126,224) or g.shape!=(2,) or s.shape!=(5,):raise ValueError('Expected depth[3,126,224],goal[2],state[5]')
    if not all(np.isfinite(x).all() for x in [d,g,s]):raise ValueError('Nonfinite input')
    if d.min()<0 or d.max()>1 or g[0]<0:raise ValueError('Depth outside[0,1] or negative distance')
    if abs(g[1])>np.pi+1e-5 or abs(s[3])>np.pi+1e-5:raise ValueError('Bearing/yaw must be radians in[-pi,pi]')
    return dict(depth_est=d,goal=g,state=s)
class Policy:
    def __init__(self,device='auto',weights=None):
        self.device=device_for(device);self.net=Network().to(self.device).eval()
        self.net.load_state_dict(torch.load(weights or ROOT/'weights/policy_state_dict.pt',map_location='cpu',weights_only=True),strict=True)
    @torch.inference_mode()
    def predict(self,depth,goal,state):
        obs=observation(depth,goal,state);sync(self.device);t=time.perf_counter()
        action,logp,value,probs=self.net.act(obs,self.device,deterministic=True);sync(self.device)
        return dict(action_id=action,action_name=['LEFT','STRAIGHT','RIGHT'][action],probabilities=probs.tolist(),value=value,policy_ms=(time.perf_counter()-t)*1000)
    def warmup(self):
        for _ in range(3):self.predict(np.zeros((3,126,224),np.float32),[10,0],[0,0,0,0,1.5])
class DepthEstimator:
    def __init__(self,device='auto',model_dir=None):
        from transformers import AutoImageProcessor,AutoModelForDepthEstimation
        self.device=device_for(device);self.dtype=torch.float16 if self.device.type=='cuda' else torch.float32
        path=str(model_dir or ROOT/'depth_model')
        proc=AutoImageProcessor.from_pretrained(path,local_files_only=True)
        self.model=AutoModelForDepthEstimation.from_pretrained(path,local_files_only=True).to(device=self.device,dtype=self.dtype).eval()
        self.hw=tuple(proc(images=np.zeros((126,224,3),np.uint8),return_tensors='pt')['pixel_values'].shape[-2:])
        if self.hw!=(294,518):raise ValueError(f'Unexpected depth input {self.hw}')
        self.mean=torch.tensor(proc.image_mean,device=self.device).view(1,3,1,1)
        self.std=torch.tensor(proc.image_std,device=self.device).view(1,3,1,1)
    @torch.inference_mode()
    def predict(self,rgb):
        if rgb.shape!=(126,224,3) or rgb.dtype!=np.uint8:raise ValueError('Expected rectified uint8 RGB[126,224,3]')
        F=torch.nn.functional
        x=torch.from_numpy(np.ascontiguousarray(rgb)).to(self.device).permute(2,0,1).unsqueeze(0).float().div_(255.)
        x=F.interpolate(x,size=self.hw,mode='bicubic',align_corners=False)
        x=((x-self.mean)/self.std).to(self.dtype)
        pred=self.model(pixel_values=x).predicted_depth
        pred=F.interpolate(pred.unsqueeze(1),size=(126,224),mode='bilinear',align_corners=False).squeeze().float().cpu().numpy()
        if not np.isfinite(pred).all():raise ValueError('Nonfinite depth')
        return np.clip((pred-pred.min())/(pred.max()-pred.min()+1e-8),0.,1.).astype(np.float32)
    def warmup(self):
        for _ in range(3):self.predict(np.zeros((126,224,3),np.uint8))
class DepthStack:
    """Nominal10Hz observations; frames[t-10,t-5,t], oldest first."""
    def __init__(self):self.reset()
    def reset(self):self.history=deque(maxlen=11);self.last_t=None
    def push(self,depth,timestamp_s):
        d=np.asarray(depth,np.float32);t=float(timestamp_s)
        if d.shape!=(126,224) or not np.isfinite(d).all() or d.min()<0 or d.max()>1 or not np.isfinite(t):raise ValueError('Invalid depth/timestamp')
        if self.last_t is not None and not .05-1e-8<=t-self.last_t<=.15+1e-8:raise ValueError('Cadence discontinuity; reset and resample to10Hz')
        if not self.history:self.history.extend(d.copy() for _ in range(11))
        else:self.history.append(d.copy())
        self.last_t=t
        return np.stack([self.history[i] for i in (0,5,10)])
class Pipeline:
    def __init__(self,device='auto',policy_device=None):
        self.policy=Policy(policy_device or device);self.depth=DepthEstimator(device);self.stack=DepthStack()
    def warmup(self):self.depth.warmup();self.policy.warmup()
    def reset(self):self.stack.reset()
    def step(self,rgb,goal,state,timestamp_s,state_timestamp_s):
        t=float(timestamp_s);st=float(state_timestamp_s)
        if not np.isfinite([t,st]).all() or abs(t-st)>.1:raise ValueError('Image/state timestamps differ by >100ms')
        observation(np.zeros((3,126,224),np.float32),goal,state)
        sync(self.depth.device);start=time.perf_counter();d=self.depth.predict(rgb);sync(self.depth.device)
        depth_ms=(time.perf_counter()-start)*1000
        result=self.policy.predict(self.stack.push(d,t),goal,state)
        result.update(timestamp_s=t,depth_ms=depth_ms,processing_ms=(time.perf_counter()-start)*1000)
        return result
