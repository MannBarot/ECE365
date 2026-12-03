import argparse,json
from pathlib import Path
import numpy as np,torch
from afn_local.runtime import Policy,ROOT
ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,default=ROOT/'examples/observation.npz');ap.add_argument('--device',default='auto',choices=['auto','cpu','cuda']);args=ap.parse_args()
torch.set_num_threads(2);p=Policy(args.device);p.warmup()
with np.load(args.input,allow_pickle=False) as x:r=p.predict(x['depth_est'],x['goal'],x['state'])
print(json.dumps(r,indent=2))
