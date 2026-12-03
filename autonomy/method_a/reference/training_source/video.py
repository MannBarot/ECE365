"""Two-view diagnostic replay; never used for numerical validation scores."""
import csv
import math
import subprocess
from pathlib import Path
import numpy as np
from monitor import atomic_json


class Video:
    def __init__(self,env,path,ffmpeg):
        import cosysairsim as a
        self.env=env;self.a=a;self.path=Path(path);self.path.mkdir(parents=True,exist_ok=True)
        self.ffmpeg=ffmpeg;self.writers={};self.logs=[]
        from chase_camera import ChaseCamera
        self.chase=ChaseCamera(env)
        self.camera_pose=self.chase.last
        self.request=[a.ImageRequest('back_center',a.ImageType.Scene,False,False)]

    def write(self,obs):
        pose=self.chase.update()
        r=self.env.client.simGetImages(self.request,vehicle_name=self.env.vehicle)[0]
        if r.height==0:raise RuntimeError('Empty chase camera image')
        raw=np.frombuffer(r.image_data_uint8,np.uint8);ch=raw.size//(r.height*r.width)
        third=raw.reshape(r.height,r.width,ch)[:,:,:3][:,:,::-1]  # AirSim BGR -> RGB
        images={'fpv':np.asarray(obs['rgb'][-1]),'third_person':third}
        for name,img in images.items():
            if not img.any():raise RuntimeError('All-black video frame: '+name)
            if name not in self.writers:
                h,w=img.shape[:2]
                cmd=[self.ffmpeg,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
                     '-s',f'{w}x{h}','-r','10','-i','-','-an','-c:v','libx264','-threads','1','-preset','ultrafast',
                     '-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(self.path/(name+'.mp4'))]
                self.writers[name]=subprocess.Popen(cmd,stdin=subprocess.PIPE)
            self.writers[name].stdin.write(np.ascontiguousarray(img).tobytes())
        self.logs.append({'frame':len(self.logs),'step':int(obs['step']),'fpv_sim_time':float(obs['t']),
            'third_person_sim_time':float(r.time_stamp*1e-9),'skew_s':float(r.time_stamp*1e-9-obs['t']),
            'behind_m':pose['behind_m'],'above_m':pose['above_m'],'look_at_cosine':pose['look_at_cosine'],
            'offset_error_m':pose['offset_error_m'],
            **{f'camera_{axis}':pose['camera_position'][i] for i,axis in enumerate('xyz')},
            **{f'vehicle_{axis}':pose['vehicle_position'][i] for i,axis in enumerate('xyz')}})

    def close(self):
        bad=[]
        for name,p in self.writers.items():
            p.stdin.close()
            if p.wait()!=0:bad.append(name)
        if self.logs:
            with (self.path/'frames.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=self.logs[0]);w.writeheader();w.writerows(self.logs)
        atomic_json(self.path/'video.json',{'replay':True,'container_fps':10,'frames':len(self.logs),
            'camera_pose':self.camera_pose,'chase_calibration':self.chase.calibration,
            'follow_mode':'per-frame rear-above yaw-stabilized; measured mount compensation','temporal_note':'Same flight, sequential camera capture; frames.csv records actual skew. Container fps is not measured control rate.',
            'effective_fpv_fps':(len(self.logs)-1)/(self.logs[-1]['fpv_sim_time']-self.logs[0]['fpv_sim_time']) if len(self.logs)>1 else None,
            'encoding_errors':bad})
        if bad:raise RuntimeError('Video encoding failed: '+str(bad))
