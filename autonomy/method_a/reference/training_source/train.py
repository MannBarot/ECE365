"""Episode-boundary on-policy PPO against the unchanged frozen benchmark."""
import argparse
import copy
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
import time
import uuid
import numpy as np
import torch
from model import Network,encode,gae,update
from monitor import atomic_json,append_json,append_csv,clean,reward,summarize_trace,aggregate,alert,confirmed,plot

ROOT=Path('/hpc/group/coursesf26ece365/afn_autonomous_forest_flight_navigation')
BENCH=ROOT/'projects/afn_benchmark'
HASH='cf4e44b0175185c6d14a2a624343e696f6c4b67f3f5da48d2dd9f7e1f6596506'
sys.path.insert(0,str(BENCH))
STOP=False
BOUNDARY_HOOK=lambda: None

def stopped(signum,frame):
    global STOP
    STOP=True

def check_stop():
    if STOP:raise InterruptedError('Signal received; resume from last committed update')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(path,net,opt,state,cfg):
    data={'model':net.state_dict(),'optimizer':opt.state_dict(),'state':state,'config':cfg,
        'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),'torch_rng':torch.get_rng_state(),
        'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,'config_hash':HASH}
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp')
    with tmp.open('wb') as f:torch.save(data,f);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)

def load(path,net,opt=None):
    data=torch.load(path,map_location='cpu',weights_only=False)
    if data['config_hash']!=HASH:raise ValueError('Checkpoint task hash mismatch')
    net.load_state_dict(data['model'])
    if opt is not None:
        opt.load_state_dict(data['optimizer']);np.random.set_state(data['numpy_rng']);random.setstate(data['python_rng'])
        torch.set_rng_state(data['torch_rng'])
        if data['cuda_rng'] is not None and torch.cuda.is_available():torch.cuda.set_rng_state_all(data['cuda_rng'])
    return data


def episode(env,net,device,sid,global_steps,update_id,cfg,trace_path,training=False,video_dir=None,cap=None):
    check_stop()
    if not training:BOUNDARY_HOOK()
    obs,info=env.reset(options={'scene_id':sid})
    initial=float(obs['goal'][0]);t0=float(info['timestamps']['t_state'])
    video=None
    if video_dir:
        from video import Video
        video=Video(env,video_dir,cfg['ffmpeg'])
        # Auxiliary setup took time: obtain fresh observations before any control action.
        env._push(env._observe());obs=env._obs();t0=float(env._cur['t_state']);initial=float(obs['goal'][0])
    rows=[];images=[];lows=[];actions=[];logps=[];values=[];rewards=[];parts_sum=dict(progress=0.,time=0.,margin=0.,terminal=0.)
    tick=time.monotonic();trace_path=Path(trace_path);trace_path.parent.mkdir(parents=True,exist_ok=True)
    try:
        with gzip.open(trace_path,'wt') as trace:
            done=False
            while not done:
                check_stop();decision_start=time.perf_counter()
                action,logp,value,probs=net.act(obs,device,deterministic=not training)
                latency=(time.perf_counter()-decision_start)*1000
                image,low=encode(obs)
                before=float(obs['goal'][0]);old_idx=obs['frame_idx'].tolist()
                new,_,term,trunc,info=env.step(action);log=info['log'];reason=info.get('episode',{}).get('reason','')
                if cap and len(rows)+1>=cap and not (term or trunc):
                    trunc=True;reason='budget_truncation' if training else 'diagnostic_cap'
                after=float(new['goal'][0]);r,parts=reward(before,after,log['clearance'],reason, cfg.get('reward_margin_m', .10) if training else .10)
                for key in parts_sum:parts_sum[key]+=parts[key]
                row=clean(dict(log)|{'scene_id':sid,'checkpoint_training_step':global_steps,
                    'global_env_step':global_steps+len(rows)+1 if training else global_steps,'update_index':update_id,
                    'config_hash':HASH,'action_probs':probs,'value_prediction':value,'action_logp':logp,
                    'distance_before':before,'distance_after':after,'actual_dt_s':log['t_state']-log['t_state_origin'],
                    'step_path_m':float(np.linalg.norm(np.array(log['pos'][:2])-log['origin_pos'][:2])),
                    'reward_total':r,'reward_parts':parts,'terminated':term,'truncated':trunc,'reason':reason,
                    'frame_idx':old_idx,'action_latency_ms':latency,'training':training})
                rows.append(row);trace.write(json.dumps(row,allow_nan=False)+'\n')
                if training:
                    images.append(image);lows.append(low);actions.append(action);logps.append(logp);values.append(value);rewards.append(r)
                if video:video.write(new)
                obs=new;done=term or trunc
                # Artificial caps are recorded as truncations above and bootstrap V(final_obs).
                if training and len(rows)%100==0:
                    print(f'[step] training={global_steps+len(rows)} scene={sid} distance={after:.2f}',flush=True)
            if training:
                bootstrap=0. if term else net.act(obs,device,deterministic=True)[2]
                adv,returns=gae(rewards,values,bootstrap,cfg['gamma'],cfg['gae_lambda'])
                rollout={'image':np.stack(images),'low':np.stack(lows),'action':np.array(actions),'logp':np.array(logps,np.float32),
                    'value':np.array(values,np.float32),'adv':adv,'return':returns}
            else:rollout=None
    finally:
        if video:video.close()
    ep=info.get('episode',{});path=sum(r['step_path_m'] for r in rows)
    summary={'scene_id':sid,'profile':sid.split('/')[1],'density':sid.split('/')[2],'split':sid.split('/')[3],
        'global_env_steps':global_steps+len(rows) if training else global_steps,'update_index':update_id,
        'method':'A-ppo-depth3','policy_id':'policy:MethodAPolicy','privileged':False,'env_version':'0.3.1',
        'index':int(sid.split('/')[-1]),'success':int(reason=='success'),'collision':int(reason.startswith('collision')),
        'reason':reason,'steps':len(rows),'sim_time_s':rows[-1]['t_state']-t0,'wall_time_s':time.monotonic()-tick,
        'path_length_m':path,'straight_line_m':env.L,'min_clearance_m':min((r['clearance'] for r in rows if r['clearance'] is not None),default=None),
        'collision_source':ep.get('collision_source'),'overrun_fraction':sum(r['overrun'] for r in rows)/len(rows),
        'n_overrun':sum(r['overrun'] for r in rows),'overrun_steps':sum(r['overrun'] for r in rows),'empty_frames':sum(r['empty_frame'] for r in rows),
        'act_latency_ms_mean':float(np.mean([r['action_latency_ms'] for r in rows])),
        'act_latency_ms_p95':float(np.percentile([r['action_latency_ms'] for r in rows],95)),
        'reward_total':sum(parts_sum.values()),**{'reward_'+k:v for k,v in parts_sum.items()},
        'discounted_return':sum(cfg['gamma']**i*r['reward_total'] for i,r in enumerate(rows)),
        'time_ratio':len(rows)*env.dt/(env.L/env.v_fwd),'path_efficiency':env.L/path if reason=='success' and path else None,
        'config_hash':HASH,'trace_path':str(trace_path),'video_replay':bool(video_dir)}
    summary.update(summarize_trace(rows,initial,t0))
    print('[episode]',json.dumps(clean(summary)),flush=True)
    return summary,rollout


def validate(env,net,device,profile,indices,out,cfg,steps,split='val'):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rows=[]
    for density in ('sparse','medium','dense'):
        for i in indices:
            sid=f'v1/{profile}/{density}/{split}/{i}';dest=out/f'{density}_{i}.json'
            if dest.exists():row=json.loads(dest.read_text())
            else:
                row,_=episode(env,net,device,sid,steps,0,cfg,out/f'{density}_{i}.jsonl.gz')
                atomic_json(dest,row)
            if row['global_env_steps']!=steps:raise ValueError('Validation checkpoint mismatch')
            rows.append(row)
    atomic_json(out/'summary.json',{'all':aggregate(rows),'by_density':{d:aggregate([r for r in rows if r['density']==d]) for d in ('sparse','medium','dense')}})
    # Rewrite from completed per-episode receipts: interrupted evaluation cannot duplicate rows.
    csvpath=out/'episodes.csv'
    if csvpath.exists():csvpath.unlink()
    for row in rows:append_csv(csvpath,row)
    return rows


def videos(env,net,device,profile,out,cfg,steps,checkpoint,smoke=False):
    out=Path(out)
    for d in (('sparse',) if smoke else ('sparse','medium','dense')):
        dest=out/f'{d}_val_0';receipt=dest/'result.json'
        if receipt.exists():continue
        sid=f'v1/{profile}/{d}/val/0'
        row,_=episode(env,net,device,sid,steps,0,cfg,dest/'trajectory.jsonl.gz',video_dir=dest,cap=30 if smoke else None)
        atomic_json(receipt,dict(row,checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),replay=True))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    cfg=json.loads((Path(__file__).with_name('config.json')).read_text())
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    if args.smoke:cfg=cfg|{'total_steps':32,'rollout_target':32,'n_epochs':1,'batch_size':16}
    atomic_json(out/'run_config.json',cfg)
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    np.random.seed(cfg['seed']);random.seed(cfg['seed']);torch.manual_seed(cfg['seed'])
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type!='cuda':raise RuntimeError('Simulator training requires the allocated GPU')
    net=Network().to(device);opt=torch.optim.Adam(net.parameters(),lr=cfg['lr_start'],eps=1e-5)
    # Warm up before reset, not during the first real control decision.
    with torch.no_grad():net(torch.zeros(1,3,126,224,device=device),torch.zeros(1,9,device=device))
    state={'steps':0,'update':0,'optimizer_steps':0,'cursor':0,'phase':'learn10','phase_start':0,
        'phase_episodes':0,'next_eval':20000,'next_milestone':100000,'history':[], 'reference':None,
        'rows':[],'last_alert_update':None,'stopped':False,'best_formal':None,'best_score':None,'finished':False}
    latest=out/'checkpoints/latest.pt'
    if latest.exists():
        loaded=load(latest,net,opt)
        if loaded['config']!=cfg:raise ValueError('Resume config changed')
        state=loaded['state']
    if state['stopped'] or state['finished']:print('Run already stopped/completed; no automatic restart.');return
    manifest={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.json','.sbatch')}
    manifest_path=out/'source_manifest.json'
    if latest.exists() and manifest_path.exists() and json.loads(manifest_path.read_text())!=manifest:
        raise ValueError('Source changed since checkpoint; use an explicitly versioned new run')
    atomic_json(manifest_path,manifest)
    benchmark_manifest={str(p.relative_to(BENCH)):sha(p) for folder in ('afn_benchmark','configs','data/forest') for p in (BENCH/folder).rglob('*') if p.is_file() and p.suffix in ('.py','.json','.yaml','.csv')}
    benchmark_path=out/'benchmark_source_manifest.json'
    if latest.exists() and benchmark_path.exists() and json.loads(benchmark_path.read_text())!=benchmark_manifest:
        raise ValueError('Benchmark source changed since checkpoint')
    atomic_json(benchmark_path,benchmark_manifest)
    epcsv=out/'monitor/episodes.csv'
    if epcsv.exists():epcsv.unlink()
    for row in state['rows']:append_csv(epcsv,row)
    from afn_benchmark.env import ForestNavEnv
    env=ForestNavEnv(str(BENCH/'configs/task_v1.yaml'))
    if env.cfg['_hash']!=HASH:raise ValueError('Frozen environment hash mismatch')
    save(latest,net,opt,state,cfg)
    attempt=uuid.uuid4().hex[:10];bulk=Path(cfg['scratch'])/out.name/attempt;bulk.mkdir(parents=True,exist_ok=True)
    atomic_json(out/'data_locations.json',{'scratch_current_attempt':str(bulk),'attempt':attempt,'resume':'Uncommitted rollout is discarded; raw attempt traces retained. Scene and step counters resume at last committed PPO update.'})
    signal.signal(signal.SIGTERM,stopped);signal.signal(signal.SIGINT,stopped)
    try:
        while True:
            check_stop()
            # Pending validation/milestones run BEFORE new collection, including on resume.
            if not args.smoke and state['steps']>=min(state['next_eval'],state['next_milestone']):
                step=state['steps'];snap=out/f'checkpoints/step_{step}.pt';save(snap,net,opt,state,cfg)
                milestone=step>=state['next_milestone']
                evaldir=out/(f"milestones/step_{state['next_milestone']}_actual_{step}/{state['phase']}/validation" if milestone else f'validation/step_{step}')
                evaluated=validate(env,net,device,state['phase'],range(20 if milestone else 4),evaldir,cfg,step)
                small=[r for r in evaluated if int(r['scene_id'].split('/')[-1])<4]
                state['history'].append(aggregate(small))
                if state['reference'] is None:state['reference']=str(snap)
                state['next_eval']=(step//20000+1)*20000
                if milestone:
                    videos(env,net,device,state['phase'],evaldir.parent/'videos',cfg,step,snap)
                    if state['phase']=='formal':
                        agg=aggregate(evaluated);score=[agg['success'],-agg['collision'],-agg['timeout']]
                        if state['best_score'] is None or score>state['best_score']:
                            state['best_score']=score;state['best_formal']=str(snap)
                    state['next_milestone']+=100000
                if alert(state['history']):
                    append_json(out/'monitor/alerts.jsonl',{'kind':'trend_alert','step':step,'phase':state['phase'],'evidence':state['history'][-3:]})
                    if step-state['phase_start']>=50000 and state['phase_episodes']>=100:
                        cdir=out/f'confirmation/step_{step}'
                        current=validate(env,net,device,state['phase'],range(20,40),cdir/'current',cfg,step)
                        ref=Network().to(device);refdata=load(state['reference'],ref)
                        reference=validate(env,ref,device,state['phase'],range(20,40),cdir/'reference',cfg,refdata['state']['steps']);del ref
                        if confirmed(current,reference):
                            state['stopped']=True
                            atomic_json(out/'monitor/early_stop.json',{'reason':'persistent_stagnation','step':step,'phase':state['phase'],
                                'current':aggregate(current),'reference':aggregate(reference),'checkpoint':str(snap),'confirmation_dir':str(cdir)})
                        else:append_json(out/'monitor/alerts.jsonl',{'kind':'confirmation_not_met_or_runtime_review','step':step,'current':aggregate(current),'reference':aggregate(reference)})
                if state['phase']=='learn10' and step>=100000:
                    state.update(phase='formal',phase_start=step,phase_episodes=0,history=[],reference=None)
                save(latest,net,opt,state,cfg)
                if state['stopped']:break
            if state['steps']>=cfg['total_steps']:break
            episodes=[];collected=0;newrows=[];start=time.monotonic()
            while collected<cfg['rollout_target']:
                sid=f"v1/{state['phase']}/{('sparse','medium','dense')[state['cursor']%3]}/train/{state['cursor']}"
                row,rollout=episode(env,net,device,sid,state['steps']+collected,state['update'],cfg,bulk/f"train_{state['cursor']}.jsonl.gz",training=True)
                episodes.append(rollout);collected+=row['steps'];newrows.append(row);state['cursor']+=1
            check_stop();stats=update(net,opt,episodes,state['steps']+collected,cfg,device)
            state['steps']+=collected;state['update']+=1;state['optimizer_steps']+=stats['optimizer_steps'];state['phase_episodes']+=len(newrows)
            state['rows'].extend(newrows);del episodes,rollout
            stats.update(global_env_steps=state['steps'],update_index=state['update'],phase=state['phase'],wall_time_s=time.monotonic()-start,
                density_steps={d:sum(r['steps'] for r in newrows if r['density']==d) for d in ('sparse','medium','dense')})
            # Model/state commit is atomic. Derived CSVs are rebuilt from the receipt on resume.
            save(latest,net,opt,state,cfg)
            append_json(out/'monitor/updates.jsonl',stats)
            for row in newrows:append_csv(out/'monitor/episodes.csv',row)
            atomic_json(out/'monitor/status.json',{'state':'training','committed_steps':state['steps'],'update':state['update'],'phase':state['phase'],
                'recent':aggregate(state['rows'][-50:]),'checkpoint':str(latest)})
            if state['update']%5==0 or args.smoke:plot([r for r in state['rows'] if r['profile']==state['phase']],out/'monitor/training_monitor.png')
            print('[update]',json.dumps(clean(stats)),flush=True)
        if args.smoke:
            snap=out/'checkpoints/smoke.pt';save(snap,net,opt,state,cfg)
            restored=Network().to(device);load(snap,restored)
            for a,b in zip(net.parameters(),restored.parameters()):assert torch.equal(a,b)
            checks=validate(env,net,device,'learn10',range(1),out/'validation',cfg,state['steps'])
            if any(r['empty_frames'] or r['overrun_fraction']>.05 for r in checks):
                raise RuntimeError('Smoke numerical validation runtime gate failed: empty frames or >5% overruns')
            videos(env,net,device,'learn10',out/'videos',cfg,state['steps'],snap,smoke=True)
            atomic_json(out/'SMOKE_PASSED.json',{'steps':state['steps'],'optimizer_steps':state['optimizer_steps'],'checkpoint_reload':True,'video':True,'source_manifest':manifest,'validation':aggregate(checks)})
        elif not state['stopped']:
            if not state['best_formal']:raise RuntimeError('Missing formal validation-selected checkpoint')
            selected=Network().to(device);data=load(state['best_formal'],selected)
            finalsteps=data['state']['steps']
            validate(env,selected,device,'formal',range(100),out/'final_validation',cfg,finalsteps)
            # Updated team rule: owner declares final version after full VAL; no automatic TEST access.
            atomic_json(out/'selected_model.json',{'checkpoint':state['best_formal'],'sha256':sha(state['best_formal']),'steps':finalsteps,'status':'awaiting_owner_final_version_declaration','test_accessed':False})
            state['finished']=True;save(latest,net,opt,state,cfg)
        plot([r for r in state['rows'] if r['profile']==state['phase']],out/'monitor/training_monitor.png')
        atomic_json(out/'monitor/status.json',{'state':'early_stopped' if state['stopped'] else ('smoke_complete' if args.smoke else 'training_and_validation_complete'),'committed_steps':state['steps'],'phase':state['phase']})
    except BaseException as exc:
        # latest remains a complete, immutable optimizer boundary. Never save a half-update.
        atomic_json(out/'monitor/interruption.json',{'error':repr(exc),'attempt':attempt,'resume_from':str(latest)})
        raise
    finally:env.close()

if __name__=='__main__':main()
