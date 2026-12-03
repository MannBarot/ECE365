"""Compare exported preprocessing against the original env method on CPU, offline."""
import ast,json,sys
from pathlib import Path
from types import SimpleNamespace
p=Path(__file__).resolve().parents[1];sys.path.insert(0,str(p))
import torch,numpy as np,cv2
torch.set_num_threads(2)
from afn_local.runtime import DepthEstimator
m=DepthEstimator('cpu');rgb=cv2.cvtColor(cv2.imread(str(p/'examples/rectified_rgb.png')),cv2.COLOR_BGR2RGB)
source=ast.parse((p/'reference/benchmark/env.py').read_text())
cls=next(n for n in source.body if isinstance(n,ast.ClassDef) and n.name=='ForestNavEnv')
fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_estimate_depth')
ctx={'np':np,'ForestNavEnv':SimpleNamespace(_depth=dict(torch=torch,model=m.model,dev=m.device,dtype=m.dtype,hw=m.hw,mean=m.mean,std=m.std))}
exec(compile(ast.Module(body=[fn],type_ignores=[]),'original_env_method','exec'),ctx)
a=m.predict(rgb);b=ctx['_estimate_depth'](SimpleNamespace(in_h=126,in_w=224),rgb)
np.testing.assert_array_equal(a,b)
print(json.dumps(dict(device='cpu',same_depth_model=True,exact_array_equal=True,max_abs_difference=float(np.abs(a-b).max()),shape=list(a.shape))))
