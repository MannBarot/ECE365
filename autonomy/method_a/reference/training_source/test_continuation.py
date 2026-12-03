import copy,importlib.util,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import train as core
from model import Network,image_batch,update
from continuation import CFG,SPEC,BASE,plateau,init,rebuild,rng_neutral

class ContinuationTests(unittest.TestCase):
    def entry(self,step,success=.62,**kw):
        return dict(step=step,n=300,valid=True,success=success,density=[.75,.65,.46],timeout=0,collision=1-success,stagnation=.02)|kw
    def test_plateau_requires_valid_stable_window(self):
        h=[self.entry(1000000+i*100000) for i in range(6)]
        self.assertTrue(plateau(h));self.assertFalse(plateau(h[:-1]))
        for field,value in [('valid',False),('success',.40),('timeout',.1),('density',[.3,.3,.3]),('stagnation',.3)]:
            bad=copy.deepcopy(h);bad[-1][field]=value;self.assertFalse(plateau(bad),field)
        h[-1]['success']=.65;self.assertFalse(plateau(h))
    def test_invalid_middle_breaks_plateau(self):
        h=[self.entry(1100000+i*100000) for i in range(6)];h[2]['valid']=False
        self.assertFalse(plateau(h))
    def test_lr_continuous_with_original_end(self):
        cfg=CFG
        lr=lambda s:cfg['lr_start']+(cfg['lr_end']-cfg['lr_start'])*min(1,max(0,(s-cfg['lr_origin'])/(cfg['total_steps']-cfg['lr_origin'])))
        self.assertAlmostEqual(lr(BASE),3e-5);self.assertAlmostEqual(lr(5000000),1e-5)
    def test_original_checkpoint_optimizer_cursor_and_rng(self):
        torch.set_num_threads(1)
        net=Network();opt=torch.optim.Adam(net.parameters(),lr=CFG['lr_start'],eps=1e-5)
        state=init(net,opt,CFG)
        data=torch.load(SPEC['base_checkpoint'],map_location='cpu',weights_only=False)
        self.assertEqual(state['steps'],800954);self.assertEqual(state['cursor'],data['state']['cursor'])
        self.assertEqual(state['update'],data['state']['update']);self.assertLessEqual(len(state['rows']),500)
        self.assertTrue(torch.equal(torch.get_rng_state(),data['torch_rng']))
        for key,val in net.state_dict().items():self.assertTrue(torch.equal(val,data['model'][key]))
        for k,v in opt.state_dict()['state'].items():
            for name,value in v.items():self.assertTrue(torch.equal(value,data['optimizer']['state'][k][name]))
    def test_minibatch_copy_matches_old_ppo(self):
        torch.set_num_threads(1);torch.manual_seed(331);np.random.seed(331)
        spec=importlib.util.spec_from_file_location('oldmodel',str(Path(SPEC['base_source'])/'model.py'))
        old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
        net=Network();other=copy.deepcopy(net);op=torch.optim.Adam(net.parameters(),lr=1e-5,eps=1e-5);oq=torch.optim.Adam(other.parameters(),lr=1e-5,eps=1e-5)
        img=np.random.rand(5,3,126,224).astype('float32');low=np.zeros((5,9),np.float32)
        with torch.no_grad():
            logits,v=net(torch.from_numpy(img),torch.from_numpy(low));dist=torch.distributions.Categorical(logits=logits);a=dist.sample();lp=dist.log_prob(a)
        ep=dict(image=img,low=low,action=a.numpy(),logp=lp.numpy(),value=v.numpy(),adv=np.arange(5,dtype=np.float32)-2,**{'return':np.arange(5,dtype=np.float32)})
        episodes=[{k:v[:2] for k,v in ep.items()},{k:v[2:] for k,v in ep.items()}]
        cfg=CFG|{'n_epochs':2,'batch_size':2,'lr_start':1e-5,'lr_end':1e-5};rng=np.random.get_state()
        expected=old.update(other,oq,episodes,801000,cfg,'cpu');np.random.set_state(rng)
        actual=update(net,op,episodes,801000,cfg,'cpu');self.assertEqual(actual,expected)
        for k,v in net.state_dict().items():torch.testing.assert_close(v,other.state_dict()[k],rtol=0,atol=0)
    def test_cap_records_truncation_and_bootstraps(self):
        class Env:
            L=10;dt=.1;v_fwd=.5
            def obs(self):return dict(goal=[10-self.n*.05,0],state=[0,0,0,0,1.5],depth_est=np.zeros((3,126,224),np.float32),frame_idx=np.array([0,0,0]))
            def reset(self,**kw):self.n=0;return self.obs(),{'timestamps':{'t_state':0}}
            def step(self,a):
                self.n+=1;t=self.n*.1
                return self.obs(),0,False,False,{'log':dict(clearance=1,t_state=t,t_state_origin=t-.1,pos=[self.n*.05,0,0],origin_pos=[(self.n-1)*.05,0,0],overrun=False,empty_frame=False,action_id=a)}
        class Net:
            def act(self,*a,**kw):return 1,-.1,3,np.array([.1,.8,.1])
        with tempfile.TemporaryDirectory() as td:
            env=Env();row,roll=core.episode(env,Net(),'cpu','v1/formal/sparse/train/0',4999997,1,CFG,Path(td)/'x.gz',training=True,cap=3)
            self.assertEqual(env.n,3);self.assertEqual(row['global_env_steps'],5000000)
            self.assertEqual(row['reason'],'budget_truncation');self.assertEqual(row['reward_terminal'],0)
            self.assertAlmostEqual(float(roll['return'][-1]),.095+.997*3,places=5)
            import gzip
            lines=[json.loads(s) for s in gzip.open(Path(td)/'x.gz','rt')]
            self.assertTrue(lines[-1]['truncated']);self.assertFalse(lines[-1]['terminated'])
    def test_validation_does_not_consume_learner_rng_on_error(self):
        import random
        random.seed(4);np.random.seed(4);torch.manual_seed(4)
        before=(random.getstate(),np.random.get_state(),torch.get_rng_state())
        @rng_neutral
        def bad():
            random.random();np.random.rand();torch.rand(1);raise RuntimeError('recycle')
        with self.assertRaises(RuntimeError):bad()
        self.assertEqual(random.getstate(),before[0]);np.testing.assert_array_equal(np.random.get_state()[1],before[1][1])
        self.assertTrue(torch.equal(torch.get_rng_state(),before[2]))
    def test_gather_indices(self):
        es=[{'image':np.arange(6).reshape(3,2)},{'image':np.arange(6,16).reshape(5,2)}]
        ids=np.array([7,0,4,4,2]);np.testing.assert_array_equal(image_batch(es,ids),np.concatenate([e['image'] for e in es])[ids])
        with self.assertRaises(IndexError):image_batch(es,[8])

if __name__=='__main__':unittest.main()
