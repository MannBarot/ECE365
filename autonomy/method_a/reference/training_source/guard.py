"""External watchdog: log process tree/cgroup and stop worker before allocation OOM."""
import argparse,os,signal,time
from pathlib import Path
from memory_watch import sample
from monitor import append_json
p=argparse.ArgumentParser();p.add_argument('--root',type=int,required=True);p.add_argument('--target',type=int,required=True)
p.add_argument('--out',required=True);a=p.parse_args();sent=None
while Path(f'/proc/{a.root}').exists() and Path(f'/proc/{a.target}').exists():
    s=sample(a.root);raw=s['cgroup'].get('memory.current',s['cgroup'].get('memory.usage_in_bytes','0'))
    mem=int(raw) if raw.isdigit() else 0
    high=mem>=48*2**30 or s['sum_rss_bytes']>=48*2**30
    if high and sent is None:
        try:os.kill(a.target,signal.SIGTERM);sent=time.monotonic();s['guard_action']='SIGTERM before OOM; uncommitted rollout discarded'
        except ProcessLookupError:break
    if sent is not None and time.monotonic()-sent>60:
        try:os.kill(a.target,signal.SIGKILL);s['guard_action']='SIGKILL after grace period'
        except ProcessLookupError:break
    append_json(Path(a.out),s);time.sleep(10)
