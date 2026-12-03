"""Offline RGB+telemetry to navigation JSONL; no hardware signals."""
import argparse,json,time
from pathlib import Path
import cv2,numpy as np,torch
from afn_local.runtime import Pipeline,ROOT
from afn_local.camera import AvataCamera
from afn_local.hardware import navigation_intent
ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,default=ROOT/'examples/frames.jsonl');ap.add_argument('--output',type=Path,default=ROOT/'outputs/replay.jsonl')
ap.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');ap.add_argument('--policy-device',choices=['cpu','cuda'])
ap.add_argument('--camera-mode',choices=['rectified','airsim','avata-preliminary'],default='rectified');ap.add_argument('--accept-preliminary-camera',action='store_true');args=ap.parse_args()
if args.camera_mode=='avata-preliminary' and not args.accept_preliminary_camera:ap.error('Video calibration unverified; use --accept-preliminary-camera for diagnostic use')
torch.set_num_threads(2);pipe=Pipeline(args.device,args.policy_device);pipe.warmup();camera=AvataCamera(ROOT/'configs/camera_profile.json')
args.output.parent.mkdir(parents=True,exist_ok=True);durations=[];heading=None
if torch.cuda.is_available():torch.cuda.reset_peak_memory_stats()
with args.input.open(encoding='utf-8') as src,args.output.open('w',encoding='utf-8') as dst:
    for line in src:
        if not line.strip():continue
        row=json.loads(line);start=time.perf_counter();image_path=Path(row['rgb'])
        if not image_path.is_absolute():image_path=args.input.parent/image_path
        bgr=cv2.imread(str(image_path))
        if bgr is None:raise ValueError(f'Cannot read {image_path}')
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        if args.camera_mode=='airsim':rgb=camera.from_sim(rgb)
        elif args.camera_mode=='avata-preliminary':rgb=camera.from_real(rgb)
        elif rgb.shape!=(126,224,3):raise ValueError('rectified mode requires calibrated224x126; arbitrary screenshots cannot just be resized')
        if row.get('reset',False):pipe.reset();heading=None
        if heading is None:heading=float(row['state'][3])+float(row['goal'][1])
        result=pipe.step(rgb,row['goal'],row['state'],row['timestamp_s'],row['state_timestamp_s'])
        result['navigation_intent']=navigation_intent(result['action_id'],row['goal'],row['state'],heading,row['timestamp_s'])
        result['file_to_intent_ms']=(time.perf_counter()-start)*1000;durations.append(result['file_to_intent_ms'])
        dst.write(json.dumps(result,allow_nan=False)+'\n');dst.flush()
summary=dict(frames=len(durations),device=str(pipe.depth.device),hardware_output=False,
    mean_ms=float(np.mean(durations)) if durations else None,p95_ms=float(np.percentile(durations,95)) if durations else None,
    fraction_over_100ms=float(np.mean(np.array(durations)>100)) if durations else None,
    note='Offline file-to-intent only; excludes live acquisition, controller/transport delays; not a closed-loop benchmark.')
if torch.cuda.is_available():summary.update(cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved())
args.output.with_suffix('.summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8');print(json.dumps(summary,indent=2))
