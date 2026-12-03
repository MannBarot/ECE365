"""Finite allocation supervisor; training resumes from atomic PPO commits."""
import argparse,json,os,signal,subprocess,time
from pathlib import Path
from continuation import CODE,fingerprint,verify
from monitor import atomic_json,append_json
ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['smoke','train']);args=ap.parse_args()
verify();stop=False;child=None
out=CODE/'runs'/args.mode;out.mkdir(parents=True,exist_ok=True)
def on_signal(*_):
    global stop
    stop=True
    if child is not None and child.poll() is None:
        try:os.killpg(child.pid,signal.SIGTERM)
        except ProcessLookupError:pass
signal.signal(signal.SIGTERM,on_signal);signal.signal(signal.SIGINT,on_signal)
def work(mode):
    global child
    if stop:raise InterruptedError('Allocation interrupted')
    child=subprocess.Popen(['timeout','--signal=TERM','--kill-after=60s','95m','bash',str(CODE/'worker.sh'),mode],start_new_session=True)
    rc=child.wait();child=None
    append_json(out/'supervisor.jsonl',dict(unix_time=time.time(),mode=mode,returncode=rc,job_id=os.environ.get('SLURM_JOB_ID')))
    if stop:raise InterruptedError('Allocation interrupted')
    return rc
if args.mode=='smoke':
    for mode in ['probe','smoke_train','smoke_verify']:
        for attempt in range(3):
            rc=work(mode)
            if rc==0:break
        else:raise RuntimeError(f'Acceptance {mode} failed three attempts')
    receipt=json.loads((CODE/'runs/smoke/SMOKE_PASSED.json').read_text());assert receipt['source']==fingerprint()
else:
    assert json.loads((CODE/'runs/smoke/SMOKE_PASSED.json').read_text())['source']==fingerprint(),'GPU acceptance required'
    failures=0;started=time.monotonic()
    # Return before the six-day allocation ends; a finite successor chain resumes.
    while time.monotonic()-started<5*86400+22*3600:
        if (out/'COMPLETE.json').exists():break
        if (out/'BLOCKED.json').exists():raise RuntimeError('Repeated failure requires inspection')
        rc=work('train')
        if rc in (0,75):failures=0
        else:failures+=1
        if failures>=3:
            atomic_json(out/'BLOCKED.json',dict(reason='three_consecutive_worker_failures',last_returncode=rc,unix_time=time.time()))
            raise RuntimeError('Three consecutive infrastructure/code failures; successors must not continue blindly')
    atomic_json(out/'allocation_end.json',dict(complete=(out/'COMPLETE.json').exists(),unix_time=time.time(),job_id=os.environ.get('SLURM_JOB_ID')))
