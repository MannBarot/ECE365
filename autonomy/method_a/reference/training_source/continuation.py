"""Versioned baseline continuation. Worker restarts never mix optimizer generations."""
import argparse,gc,json,os,random,signal,sys,time,uuid
from functools import wraps
from pathlib import Path
import numpy as np
import torch
import train as core
from model import Network,update
from monitor import atomic_json,append_json,append_csv,aggregate,alert,confirmed,plot
from memory_watch import process_info,cgroup_memory

CODE=Path(__file__).resolve().parent
CFG=json.loads((CODE/'config.json').read_text())
SPEC=json.loads((CODE/'provenance.json').read_text())
BASE=SPEC['base_steps']
class Recycle(Exception):pass

def rng_neutral(fn):
    @wraps(fn)
    def wrapped(*args,**kwargs):
        rng=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        try:return fn(*args,**kwargs)
        finally:
            random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
            if rng[3] is not None:torch.cuda.set_rng_state_all(rng[3])
    return wrapped

core.validate=rng_neutral(core.validate)
core.videos=rng_neutral(core.videos)

def fingerprint():
    return {p.name:core.sha(p) for p in CODE.iterdir() if p.suffix in ('.py','.json','.sbatch','.sh') and p.name!='source_manifest.json'}

def verify():
    assert fingerprint()==json.loads((CODE/'source_manifest.json').read_text()),'Continuation source changed'
    assert core.sha(SPEC['base_checkpoint'])==SPEC['base_checkpoint_sha256'],'Original checkpoint changed'
    for name,h in SPEC['base_source_hashes'].items():assert core.sha(Path(SPEC['base_source'])/name)==h, name
    for name,h in SPEC['benchmark_source'].items():assert core.sha(core.BENCH/name)==h,name

def mark(out,event,**kw):
    append_json(out/'monitor/memory_events.jsonl',dict(unix_time=time.time(),event=event,pid=os.getpid(),
        python_rss_bytes=process_info(os.getpid())['rss'],cuda_allocated=torch.cuda.memory_allocated() if torch.cuda.is_available() else 0,
        cuda_reserved=torch.cuda.memory_reserved() if torch.cuda.is_available() else 0,**kw))

def usage():
    cg=cgroup_memory(os.getpid()); raw=cg.get('memory.current',cg.get('memory.usage_in_bytes','0'))
    return int(raw) if raw.isdigit() else 0

def plateau(history,cfg=CFG):
    """Operational VAL plateau, not global optimality. Invalid checkpoints break a window."""
    n=cfg['plateau_window']
    if len(history)<n or history[-1]['step']<cfg['plateau_min_steps']:return False
    recent=history[-n:]
    if not all(h['valid'] and h['n']==300 for h in recent):return False
    scores=[h['success'] for h in recent]
    best=max((h for h in history if h['valid']),key=lambda h:h['success'])
    firstbest=max(h['success'] for h in history[:len(history)-n+1] if h['valid'])
    last=recent[-1]
    return bool(max(scores)-min(scores)<=cfg['plateau_range']+1e-9 and
        max(scores)-firstbest<cfg['plateau_min_gain']-1e-9 and
        min(scores)>=cfg['baseline_success'] and
        last['success']>=best['success']-cfg['plateau_near_best']-1e-9 and
        all(a>=b-cfg['plateau_density_drop']-1e-9 for a,b in zip(last['density'],best['density'])) and
        max(h['timeout'] for h in recent)<=.02 and
        last['timeout']<=recent[0]['timeout']+cfg['plateau_timeout_increase']+1e-9 and
        last['stagnation']<=recent[0]['stagnation']+cfg['plateau_stagnation_increase']+1e-9)

def val_entry(rows,step):
    a=aggregate(rows)
    return dict(step=step,n=len(rows),valid=a['runtime_valid'],success=a['success']/len(rows),
        timeout=a['timeout']/len(rows),collision=a['collision']/len(rows),
        stagnation=float(np.mean([r['stagnation_fraction'] or 0 for r in rows])),
        density=[sum(r['reason']=='success' for r in rows if r['density']==d)/sum(r['density']==d for r in rows) for d in ('sparse','medium','dense')])

def init(net,opt,cfg):
    data=core.load(SPEC['base_checkpoint'],net,opt);old=data['state'];assert old['steps']==BASE
    state=dict(steps=BASE,update=old['update'],optimizer_steps=old['optimizer_steps'],cursor=old['cursor'],
        rows=old['rows'][-500:],next_eval=820000,next_full=900000,history=[],full_history=[],
        best=SPEC['base_checkpoint'],best_score=[158,-142,0],plateau_candidate=None,stopped=False,finished=False,reason=None,last_commit=None)
    # Model, Adam moments, all learner RNGs and scene cursor are inherited; no reseeding.
    for group in opt.param_groups:group['lr']=cfg['lr_start']
    del data,old
    return state

def rebuild(out,state):
    if state.get('last_commit'):
        atomic_json(out/f"commits/update_{state['update']:07d}.json",state['last_commit'])
    records=[];stats=[]
    for p in sorted((out/'commits').glob('update_*.json')):
        item=json.loads(p.read_text())
        if item['stats']['update_index']<=state['update']:records.extend(item['rows']);stats.append(item['stats'])
    for name,rs in [('episodes.csv',records),('updates.csv',stats)]:
        tmp=out/'monitor'/('rebuild_'+name)
        if tmp.exists():tmp.unlink()
        for r in rs:append_csv(tmp,r)
        if tmp.exists():os.replace(tmp,out/'monitor'/name)
    plot(records,out/'monitor/training_monitor.png')
    if state['full_history']:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        h=state['full_history'];fig,ax=plt.subplots(figsize=(9,5))
        for k in ['success','collision','timeout']:ax.plot([e['step'] for e in h],[e[k] for e in h],'.-',label=k)
        invalid=[e for e in h if not e['valid']]
        if invalid:ax.scatter([e['step'] for e in invalid],[e['success'] for e in invalid],color='orange',marker='x',label='runtime invalid')
        ax.axhline(158/300,color='gray',linestyle='--',label='original baseline')
        ax.set(xlabel='Cumulative training environment steps',ylabel='Fraction',ylim=(0,1));ax.legend();ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(out/'monitor/validation_curve.png',dpi=160);plt.close(fig)

def run(mode):
    verify();cfg=dict(CFG)
    smoke=mode.startswith('smoke')
    out=CODE/'runs'/('smoke' if smoke else 'train');out.mkdir(parents=True,exist_ok=True)
    if smoke:cfg.update(total_steps=BASE+96,rollout_target=32,n_epochs=1,batch_size=16)
    atomic_json(out/'run_config.json',cfg)
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    if not torch.cuda.is_available():raise RuntimeError('Allocated GPU required')
    device=torch.device('cuda');net=Network().to(device);opt=torch.optim.Adam(net.parameters(),lr=cfg['lr_start'],eps=1e-5)
    latest=out/'checkpoints/latest.pt'
    if latest.exists():
        data=core.load(latest,net,opt);assert data['config']==cfg;state=data['state'];del data
    else:state=init(net,opt,cfg);core.save(latest,net,opt,state,cfg)
    if state['finished']:return 0
    if state.get('last_commit'):atomic_json(out/f"commits/update_{state['update']:07d}.json",state['last_commit'])
    started=time.monotonic();initial_step=state['steps']
    def status(kind,**extra):
        atomic_json(out/'monitor/status.json',dict(state=kind,committed_steps=state['steps'],target_steps=cfg['total_steps'],
            remaining_steps=cfg['total_steps']-state['steps'],update=state['update'],best_checkpoint=state['best'],
            job_id=os.environ.get('SLURM_JOB_ID'),unix_time=time.time(),**extra))
    def boundary():
        core.check_stop()
        rss=process_info(os.getpid())['rss'];cg=usage()
        if time.monotonic()-started>=cfg['max_worker_seconds'] or rss>=cfg['soft_rss_gib']*2**30 or cg>=cfg['soft_cgroup_gib']*2**30:
            raise Recycle('Safe-boundary resource recycle')
    core.BOUNDARY_HOOK=boundary
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,core.stopped)
    # Env initialization/diagnostics must not perturb the resumed learner RNG stream.
    rng=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())
    from afn_benchmark.env import ForestNavEnv
    env=ForestNavEnv(str(core.BENCH/'configs/task_v1.yaml'));assert env.cfg['_hash']==core.HASH
    with torch.no_grad():net(torch.zeros(1,3,126,224,device=device),torch.zeros(1,9,device=device))
    random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2]);torch.cuda.set_rng_state_all(rng[3]);del rng
    attempt=uuid.uuid4().hex[:10];bulk=Path(cfg['scratch'])/out.name/attempt;bulk.mkdir(parents=True,exist_ok=True)
    mark(out,'env_ready',step=state['steps']);status('worker_ready')
    try:
        if mode=='smoke_verify':
            assert state['steps']==BASE+96,'Exact smoke cap not reached'
            receipt=json.loads((out/'SMOKE_TRAINED.json').read_text());assert receipt['source']==fingerprint()
            assert receipt['checkpoint_sha256']==core.sha(latest)
            rows=core.validate(env,net,device,'formal',range(1),out/'validation',cfg,state['steps'])
            if not aggregate(rows)['runtime_valid']:raise RuntimeError('Smoke runtime gate failed')
            core.videos(env,net,device,'formal',out/'videos',cfg,state['steps'],latest,smoke=True)
            atomic_json(out/'SMOKE_PASSED.json',dict(source=fingerprint(),checkpoint_sha256=core.sha(latest),
                steps=state['steps'],fresh_simulator_reload=True,validation=aggregate(rows),native_leak_fixed=False))
            status('smoke_complete');return 0
        while True:
            boundary()
            if not smoke and (state['steps']>=state['next_eval'] or state['steps']>=cfg['total_steps']):
                step=state['steps'];full=step>=state['next_full'] or step==cfg['total_steps']
                snap=out/f'checkpoints/step_{step}.pt'
                if not snap.exists():core.save(snap,net,opt,state,cfg)
                dest=out/f'validation/step_{step}'
                status('full_validation' if full else 'diagnostic_validation',validation_dir=str(dest))
                rows=core.validate(env,net,device,'formal',range(100 if full else 4),dest,cfg,step)
                small=[r for r in rows if int(r['scene_id'].split('/')[-1])<4]
                # Idempotent after retries: history is committed only after all pending work.
                history=state['history']+[aggregate(small)]
                stop_reason=None
                if alert(history):
                    append_json(out/'monitor/alerts.jsonl',dict(kind='timeout_stagnation',step=step,evidence=history[-3:]))
                    current=core.validate(env,net,device,'formal',range(20,40),out/f'confirmation/timeout_{step}',cfg,step)
                    b=Path(SPEC['base_checkpoint']).parents[1]/'final_validation'
                    refs=[json.loads((b/f'{d}_{i}.json').read_text()) for d in ('sparse','medium','dense') for i in range(20,40)]
                    if confirmed(current,refs):stop_reason='confirmed_timeout_stagnation'
                if full:
                    entry=val_entry(rows,step);history_full=state['full_history']+[entry]
                    candidate=plateau(history_full,cfg)
                    prior=state['plateau_candidate']
                    if candidate and prior is not None and step-prior['step']>=cfg['full_eval_interval']-5000 and max(h['success'] for h in history_full if h['valid'])-prior['best_success']<cfg['plateau_min_gain']:
                        stop_reason=stop_reason or 'confirmed_validation_plateau'
                    # Video completion is required before advancing the milestone counter.
                    status('milestone_videos',validation=aggregate(rows))
                    core.videos(env,net,device,'formal',out/f'videos/step_{step}',cfg,step,snap)
                    a=aggregate(rows);score=[a['success'],-a['collision'],-a['timeout']]
                    if a['runtime_valid'] and score>state['best_score']:state.update(best=str(snap),best_score=score)
                    state['full_history']=history_full
                    state['plateau_candidate']=dict(step=step,best_success=max(h['success'] for h in history_full if h['valid'])) if candidate else None
                    state['next_full']=(step//cfg['full_eval_interval']+1)*cfg['full_eval_interval']
                    atomic_json(out/'monitor/convergence.json',dict(step=step,criterion_met=candidate,
                        confirmation=stop_reason=='confirmed_validation_plateau',history=history_full,stop_reason=stop_reason))
                state['history']=history[-6:];state['next_eval']=(step//cfg['eval_interval']+1)*cfg['eval_interval']
                if stop_reason:state.update(stopped=True,reason=stop_reason)
                core.save(latest,net,opt,state,cfg);rebuild(out,state)
            if state['stopped'] or state['steps']>=cfg['total_steps']:
                if smoke:
                    atomic_json(out/'SMOKE_TRAINED.json',dict(source=fingerprint(),steps=state['steps'],checkpoint_sha256=core.sha(latest)))
                    status('smoke_trained');return 0
                state['finished']=True;state['reason']=state['reason'] or 'cumulative_step_cap'
                core.save(latest,net,opt,state,cfg)
                atomic_json(out/'selected_model.json',dict(checkpoint=state['best'],sha256=core.sha(state['best']),
                    status='awaiting_owner_final_version_declaration',test_accessed=False,score=state['best_score']))
                atomic_json(out/'COMPLETE.json',dict(steps=state['steps'],reason=state['reason'],selected_checkpoint=state['best']))
                rebuild(out,state);status('complete',reason=state['reason']);return 0
            if state['steps']-initial_step>=cfg['segment_steps']:raise Recycle('10k segment completed')
            episodes=[];newrows=[];collected=0;cursor=state['cursor'];start=time.monotonic()
            mark(out,'collection_start',step=state['steps']);status('training')
            while collected<cfg['rollout_target'] and state['steps']+collected<cfg['total_steps']:
                sid=f"v1/formal/{('sparse','medium','dense')[cursor%3]}/train/{cursor}"
                cap=cfg['total_steps']-state['steps']-collected
                row,rollout=core.episode(env,net,device,sid,state['steps']+collected,state['update'],cfg,bulk/f'train_{cursor}.jsonl.gz',training=True,cap=cap)
                episodes.append(rollout);del rollout
                newrows.append(row);collected+=row['steps'];cursor+=1
            core.check_stop();mark(out,'update_start',step=state['steps'])
            stats=update(net,opt,episodes,state['steps']+collected,cfg,device)
            del episodes;gc.collect()
            state['steps']+=collected;state['update']+=1;state['optimizer_steps']+=stats['optimizer_steps'];state['cursor']=cursor
            state['rows']=(state['rows']+newrows)[-500:]
            stats.update(global_env_steps=state['steps'],update_index=state['update'],wall_time_s=time.monotonic()-start)
            state['last_commit']=dict(stats=stats,rows=newrows)
            core.save(latest,net,opt,state,cfg)
            atomic_json(out/f"commits/update_{state['update']:07d}.json",state['last_commit'])
            append_json(out/'monitor/updates.jsonl',stats)
            for row in newrows:append_csv(out/'monitor/episodes.csv',row)
            mark(out,'update_end',step=state['steps']);status('training',recent=aggregate(state['rows'][-50:]))
            print('[update]',json.dumps(stats),flush=True)
    except Recycle as exc:
        mark(out,'planned_recycle',reason=str(exc),step=state['steps']);status('recycling',reason=str(exc));return 75
    except BaseException as exc:
        atomic_json(out/'monitor/interruption.json',dict(error=repr(exc),attempt=attempt,resume_from=str(latest),unix_time=time.time()))
        raise
    finally:
        env.close()
        try:env.client.client.close()
        except Exception:pass
        mark(out,'env_closed',step=state['steps'])

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['train','smoke_train','smoke_verify','verify']);args=a.parse_args()
    if args.mode=='verify':verify()
    else:sys.exit(run(args.mode))
