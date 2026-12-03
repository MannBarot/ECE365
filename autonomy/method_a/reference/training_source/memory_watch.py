"""External job-tree and cgroup host-memory sampler; does not hold training data."""
import argparse,json,time,os
from pathlib import Path


def cgroup_memory(pid):
    result={}
    try:
        lines=Path(f'/proc/{pid}/cgroup').read_text().splitlines()
        for line in lines:
            _,controllers,rel=line.split(':',2)
            if not controllers:
                base=Path('/sys/fs/cgroup')/rel.lstrip('/')
                names=['memory.current','memory.peak','memory.max','memory.stat','memory.events']
            elif 'memory' in controllers.split(','):
                base=Path('/sys/fs/cgroup/memory')/rel.lstrip('/')
                names=['memory.usage_in_bytes','memory.max_usage_in_bytes','memory.limit_in_bytes','memory.stat','memory.failcnt']
            else:continue
            for name in names:
                p=base/name
                if p.exists():result[name]=p.read_text().strip()
    except (OSError,ValueError):pass
    return result

def process_info(pid):
    root=Path(f'/proc/{pid}')
    fields={}
    for line in (root/'status').read_text().splitlines():
        key,_,value=line.partition(':');fields[key]=value.strip()
    return {'pid':int(pid),'ppid':int(fields['PPid']),'name':fields['Name'],
            'rss':int(fields.get('VmRSS','0 kB').split()[0])*1024,
            'vms':int(fields.get('VmSize','0 kB').split()[0])*1024}

def sample(pid):
    all_rows={}
    for root in Path('/proc').iterdir():
        if not root.name.isdigit():continue
        try:all_rows[int(root.name)]=process_info(root.name)
        except (OSError,ValueError,KeyError):pass
    included={pid};changed=True
    while changed:
        before=len(included)
        included.update(k for k,v in all_rows.items() if v['ppid'] in included)
        changed=len(included)!=before
    rows=[all_rows[k] for k in sorted(included) if k in all_rows]
    return {'unix_time':time.time(),'root_pid':pid,'processes':rows,'sum_rss_bytes':sum(r['rss'] for r in rows),'cgroup':cgroup_memory(pid)}

def main():
    a=argparse.ArgumentParser();a.add_argument('--pid',type=int,required=True);a.add_argument('--out',required=True);args=a.parse_args()
    p=Path(args.out);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a',buffering=1) as f:
        while Path(f'/proc/{args.pid}').exists():
            try:f.write(json.dumps(sample(args.pid))+'\n')
            except ProcessLookupError:break
            time.sleep(10)
if __name__=='__main__':main()
