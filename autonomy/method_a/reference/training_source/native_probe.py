"""Short diagnostic only: no claim of a native leak fix from a short run."""
import json,os,time
from pathlib import Path
import cosysairsim as airsim
from continuation import CODE,mark
from memory_watch import sample
from monitor import atomic_json
import train as core
from afn_benchmark.env import ForestNavEnv
out=CODE/'runs/probe';out.mkdir(parents=True,exist_ok=True)
root_pid=int(os.environ['WATCH_ROOT_PID']);samples=[]
def snap(phase):
    s=sample(root_pid);s['phase']=phase;samples.append(s);atomic_json(out/'probe.json',samples)
env=ForestNavEnv(str(core.BENCH/'configs/task_v1.yaml'))
try:
    env.reset(options={'scene_id':'v1/formal/medium/val/0'});snap('initial')
    time.sleep(30);snap('idle_30s')
    t=time.monotonic();n=0
    while time.monotonic()-t<60:
        env.client.simGetImages([airsim.ImageRequest('front_center',airsim.ImageType.Scene,False,False)],vehicle_name=env.vehicle)
        n+=1;time.sleep(.1)
    snap('fixed_camera_60s')
    for i in range(6):
        env.reset(options={'scene_id':f'v1/formal/medium/val/{i}'});snap(f'reset_{i}')
    before=len(env.client.simListSceneObjects('.*'))
    result=env.client.simRunConsoleCommand('obj gc')
    time.sleep(5);snap('after_diagnostic_gc')
    atomic_json(out/'summary.json',dict(captures=n,actors_before_gc=before,
        actors_after_gc=len(env.client.simListSceneObjects('.*')),console_gc_accepted=result,
        conclusion='Short attribution probe only. Native allocator leak not established or fixed; long run uses bounded simulator lifetimes.'))
finally:
    env.close()
    try:env.client.client.close()
    except Exception:pass
