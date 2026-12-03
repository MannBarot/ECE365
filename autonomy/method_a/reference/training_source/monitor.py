"""Diagnostics do not alter environment termination or provide actor observations."""
import csv
import json
import math
import os
from pathlib import Path
import numpy as np


def clean(v):
    if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [clean(x) for x in v]
    if isinstance(v,np.ndarray):return clean(v.tolist())
    if isinstance(v,np.generic):return clean(v.item())
    if isinstance(v,float) and not math.isfinite(v):return None
    return v


def atomic_json(path, data):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w') as f:json.dump(clean(data),f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)


def append_json(path,data):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a') as f:f.write(json.dumps(clean(data),allow_nan=False)+'\n')


def append_csv(path,row):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);new=not p.exists()
    with p.open('a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(row));
        if new:w.writeheader()
        w.writerow(clean(row));f.flush()


def reward(before,after,clearance,reason,margin_m=.10):
    if margin_m <= 0: raise ValueError("Reward margin must be positive")
    parts={'progress':2*(before-after),'time':-.005,'margin':-.02*float(np.clip((margin_m-clearance)/margin_m,0,1)),
        'terminal':{'success':20.,'collision_tree':-20.,'collision_other':-20.,'out_of_bounds':-20.}.get(reason,0.)}
    return sum(parts.values()),parts


def summarize_trace(rows,initial_distance,initial_time):
    times=np.array([initial_time]+[r['t_state'] for r in rows],float)
    ds=np.array([initial_distance]+[r['distance_after'] for r in rows],float)
    path=np.array([0.]+[r['step_path_m'] for r in rows]).cumsum()
    eligible=stalled=longest=run=0.; moving=low=0; invalid=0
    # Mark at t_i using [t_i-10,t_i], then count the following interval, once.
    for i in range(1,len(times)-1):
        if times[i]-times[0]<10:continue
        lo=int(np.searchsorted(times,times[i]-10,side='right'))-1
        dt=times[i+1]-times[i]
        bad=dt<=0 or dt>.5 or np.any(np.diff(times[max(0,lo):i+2])<=0) or any(
            r.get('empty_frame',False) or r.get('actual_dt_s',0)>.5 for r in rows[max(0,lo):i+1])
        if bad:invalid+=1;run=0;continue
        eligible+=dt
        progress=np.interp(times[i]-10,times,ds)-ds[i]
        stuck=progress<.2 and ds[i]>.5
        if stuck:
            stalled+=dt;run+=dt;longest=max(longest,run)
            movement=path[i]-np.interp(times[i]-10,times,path)
            moving+=int(movement>1);low+=int(movement<=1)
        else:run=0
    n=len(rows);probs=np.array([r['action_probs'] for r in rows]);acts=np.array([r['action_id'] for r in rows])
    return {'best_progress':float(1-ds.min()/initial_distance),'end_progress':float(1-ds[-1]/initial_distance),
        'initial_distance_m':initial_distance,'final_distance_m':float(ds[-1]),'min_goal_distance_m':float(ds.min()),
        'stagnation_fraction':stalled/eligible if eligible else None,'eligible_time_s':eligible,
        'longest_stagnation_s':longest,'unproductive_moving_windows':moving,'low_motion_windows':low,
        'invalid_windows':invalid,'runtime_valid':bool(invalid==0 and all(r['actual_dt_s']>0 for r in rows)
            and not any(r['empty_frame'] for r in rows) and sum(r['overrun'] for r in rows)/max(n,1)<=.01),
        'action_left_fraction':float(np.mean(acts==0)),'action_straight_fraction':float(np.mean(acts==1)),
        'action_right_fraction':float(np.mean(acts==2)),'action_switches':int(np.sum(acts[1:]!=acts[:-1])),
        'mean_action_entropy':float(-(probs*np.log(probs+1e-12)).sum(1).mean())}


def aggregate(rows):
    return {'n':len(rows),'success':sum(r['reason']=='success' for r in rows),
        'timeout':sum(r['reason']=='timeout' for r in rows),
        'collision':sum(r['reason'].startswith('collision') for r in rows),
        'out_of_bounds':sum(r['reason']=='out_of_bounds' for r in rows),
        'stalled_timeout':sum(r['reason']=='timeout' and (r['stagnation_fraction'] or 0)>.4 for r in rows),
        'best_progress':float(np.mean([r['best_progress'] for r in rows])),
        'end_progress':float(np.mean([r['end_progress'] for r in rows])),
        'runtime_valid':all(r['runtime_valid'] for r in rows)}


def paired_improvement(current,reference):
    c={r['scene_id']:r for r in current};r={r['scene_id']:r for r in reference}
    if set(c)!=set(r):raise ValueError('Different confirmation scene sets')
    return {k:float(np.mean([c[s][k]-r[s][k] for s in c])) for k in ('best_progress','end_progress')}


def alert(history):
    if len(history)<3:return False
    h=history[-3:]
    if not all(x['n']==12 and x['runtime_valid'] and x['timeout']>=8 and x['success']<=2 and x['stalled_timeout']>=6 for x in h):return False
    return h[2]['best_progress']-h[0]['best_progress']<.05 and h[2]['end_progress']-h[0]['end_progress']<.05


def confirmed(current,reference):
    c,r=aggregate(current),aggregate(reference);delta=paired_improvement(current,reference)
    return bool(c['n']==60 and r['n']==60 and c['runtime_valid'] and r['runtime_valid'] and
        c['timeout']>=36 and c['success']<=12 and c['stalled_timeout']*2>=c['timeout'] and
        c['success']-r['success']<3 and delta['best_progress']<.05 and delta['end_progress']<.05)


def plot(rows,out):
    if not rows:return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(3,2,figsize=(13,11)); x=[r['global_env_steps'] for r in rows]
    def rolling(key):
        vals=[r[key] for r in rows];return [np.mean([v for v in vals[max(0,i-49):i+1] if v is not None]) if any(v is not None for v in vals[max(0,i-49):i+1]) else np.nan for i in range(len(vals))]
    for reason in ('success','timeout','collision','out_of_bounds'):
        vals=[float(r['reason'].startswith('collision') if reason=='collision' else r['reason']==reason) for r in rows]
        axs[0,0].plot(x,[np.mean(vals[max(0,i-49):i+1]) for i in range(len(vals))],label=reason)
    for key in ('best_progress','end_progress'):axs[0,1].plot(x,rolling(key),label=key)
    for key in ('stagnation_fraction',):axs[1,0].plot(x,rolling(key),label=key)
    for key in ('reward_total','reward_progress','reward_time','reward_margin','reward_terminal'):axs[1,1].plot(x,rolling(key),label=key)
    for d in ('sparse','medium','dense'):
        rr=[r for r in rows if r['density']==d];v=[float(r['reason']=='success') for r in rr]
        axs[2,0].plot([r['global_env_steps'] for r in rr],[np.mean(v[max(0,i-19):i+1]) for i in range(len(v))],label=d)
    axs[2,1].plot(x,rolling('overrun_fraction'),label='overrun fraction')
    for ax in axs.flat:ax.legend(fontsize=8);ax.set_xlabel('Training environment steps');ax.grid(alpha=.2)
    fig.suptitle('Training diagnostics (rolling windows; not formal test results)');fig.tight_layout()
    tmp=Path(out).with_suffix('.tmp.png');fig.savefig(tmp,dpi=120);plt.close(fig);os.replace(tmp,out)
