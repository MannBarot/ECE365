import copy
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from model import Network,encode,gae,update
from monitor import reward,summarize_trace,alert,confirmed,aggregate,atomic_json
from train import save,load

def trace(duration=30,velocity=0.,oscillate=False):
    rows=[];last=np.array([0.,0.])
    for i in range(1,int(duration*10)+1):
        t=i/10;x=velocity*t;y=.5*np.sin(t*3) if oscillate else 0
        pos=np.array([x,y]);d=np.linalg.norm(np.array([10.,0])-pos)
        rows.append(dict(t_state=t,distance_after=d,step_path_m=float(np.linalg.norm(pos-last)),empty_frame=False,
            actual_dt_s=.1,action_id=1,action_probs=[.1,.8,.1],overrun=False))
        last=pos
    return rows

class Tests(unittest.TestCase):
    def test_terminal_and_truncation_bootstrap(self):
        a,r=gae([1,2],[.5,.7],0,.9,1)
        np.testing.assert_allclose(r,[2.8,2],rtol=1e-6)
        a,r=gae([1,2],[.5,.7],3,.9,1)
        np.testing.assert_allclose(r,[5.23,4.7],rtol=1e-6)
    def test_no_cross_episode_gae(self):
        _,a=gae([1],[0],0);_,b=gae([100],[0],0)
        self.assertEqual(float(a[0]),1);self.assertEqual(float(b[0]),100)
    def test_reward_components(self):
        r,p=reward(10,9.95,.2,'');self.assertAlmostEqual(r,.095)
        self.assertEqual(reward(1,1,.05,'collision_tree')[1]['terminal'],-20)
        self.assertAlmostEqual(reward(1,1,.05,'')[1]['margin'],-.01)
    def test_stagnation_vs_progress(self):
        stuck=summarize_trace(trace(),10,0);moving=summarize_trace(trace(15,.5),10,0)
        self.assertAlmostEqual(stuck['stagnation_fraction'],1)
        self.assertEqual(moving['stagnation_fraction'],0)
        self.assertGreater(stuck['longest_stagnation_s'],19)
    def test_oscillation_and_short_episode(self):
        s=summarize_trace(trace(30,oscillate=True),10,0)
        self.assertGreater(s['unproductive_moving_windows'],0)
        self.assertIsNone(summarize_trace(trace(5),10,0)['stagnation_fraction'])
    def test_runtime_invalid_not_policy_failure(self):
        rows=trace();rows[120]['empty_frame']=True
        self.assertFalse(summarize_trace(rows,10,0)['runtime_valid'])
    def test_alert_requires_three_and_no_progress(self):
        h=dict(n=12,runtime_valid=True,timeout=9,success=1,stalled_timeout=7,best_progress=.2,end_progress=.1)
        self.assertFalse(alert([h,h]));self.assertTrue(alert([h,h,h]))
        self.assertFalse(alert([h,h,h|{'best_progress':.4}]))
        self.assertFalse(alert([h,h,h|{'runtime_valid':False}]))
    def test_paired_confirmation(self):
        rows=[dict(scene_id=str(i),reason='timeout',stagnation_fraction=.8,best_progress=.2,end_progress=.1,runtime_valid=True) for i in range(60)]
        self.assertTrue(confirmed(rows,rows[::-1]))
        self.assertFalse(confirmed([r|{'best_progress':.4} for r in rows],rows))
        with self.assertRaises(ValueError):confirmed(rows,rows[:-1])
    def test_policy_ignores_privileged(self):
        obs={'depth_est':np.zeros((3,126,224),np.float32),'goal':[10,0],'state':[0,0,0,0,1.5]}
        a=encode(obs);b=encode(obs|{'privileged':{'trunks':[123]},'depth_gt':999})
        np.testing.assert_array_equal(a[0],b[0]);np.testing.assert_array_equal(a[1],b[1]);self.assertEqual(a[1].shape,(9,))
    def test_update_checkpoint_rng_resume(self):
        torch.set_num_threads(1);torch.manual_seed(331);np.random.seed(331)
        cfg=json.loads(Path(__file__).with_name('config.json').read_text())|{'n_epochs':1,'batch_size':2}
        net=Network();opt=torch.optim.Adam(net.parameters(),lr=1e-4,eps=1e-5)
        image=np.random.rand(4,3,126,224).astype('float32');low=np.zeros((4,9),np.float32)
        with torch.no_grad():
            logits,v=net(torch.from_numpy(image),torch.from_numpy(low));dist=torch.distributions.Categorical(logits=logits)
            actions=dist.sample();old=dist.log_prob(actions)
        ep={'image':image,'low':low,'action':actions.numpy(),'logp':old.numpy(),'value':v.numpy(),'adv':np.array([1,-1,2,-2],np.float32),'return':np.array([1,0,2,-1],np.float32)}
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'model.pt';save(path,net,opt,{'steps':0},cfg)
            stats=update(net,opt,[ep],4,cfg,'cpu');expected=copy.deepcopy(net.state_dict())
            self.assertGreater(stats['optimizer_steps'],0)
            load(path,net,opt);update(net,opt,[ep],4,cfg,'cpu')
            for key,value in net.state_dict().items():torch.testing.assert_close(value,expected[key],rtol=0,atol=0)
    def test_json_no_nonfinite(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.json';atomic_json(p,{'x':float('inf')});self.assertEqual(json.loads(p.read_text()),{'x':None})

if __name__=='__main__':unittest.main(verbosity=2)
