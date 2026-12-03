import unittest,importlib.util
from pathlib import Path
import numpy as np
import torch
from afn_local.runtime import Policy,DepthStack,observation,ROOT
from afn_local.hardware import navigation_intent,observation_from_ned,ControllerAdapter
class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);cls.p=Policy('cpu')
    def test_weights_and_predictions_match_original(self):
        spec=importlib.util.spec_from_file_location('original_model',ROOT/'reference/training_source/model.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        old=m.Network().eval();data=torch.load(ROOT/'weights/training_checkpoint_4701019.pt',map_location='cpu',weights_only=False);old.load_state_dict(data['model'])
        self.assertEqual(data['state']['steps'],4701019)
        for k,v in self.p.net.state_dict().items():self.assertTrue(torch.equal(v,old.state_dict()[k]))
        with np.load(ROOT/'examples/observation.npz') as x:real={k:x[k] for k in x.files}
        rng=np.random.default_rng(41)
        cases=[real]+[dict(depth_est=rng.random((3,126,224),dtype=np.float32),goal=[10,.3],state=[.2,-.1,0,1,1.5]) for _ in range(5)]
        for obs in cases:
            obs={k:np.asarray(v,np.float32) for k,v in obs.items()}
            expected=old.act(obs,'cpu',deterministic=True);actual=self.p.predict(obs['depth_est'],obs['goal'],obs['state'])
            self.assertEqual(actual['action_id'],expected[0]);self.assertEqual(actual['value'],expected[2]);np.testing.assert_array_equal(actual['probabilities'],expected[3])
    def test_history_stride_and_padding(self):
        s=DepthStack();d=np.zeros((126,224),np.float32)
        np.testing.assert_array_equal(s.push(d,0),np.stack([d]*3))
        for i in range(1,11):x=s.push(d+i/10,i/10)
        np.testing.assert_allclose(x[:,0,0],[0,.5,1])
        with self.assertRaises(ValueError):s.push(d,1)
        s.reset();s.push(d,5)
        with self.assertRaises(ValueError):s.push(d,5.4)
    def test_missing_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):observation(np.zeros((1,126,224)),[10,0],[0,0,0,0,1.5])
        with self.assertRaises(ValueError):self.p.predict(np.zeros((3,126,224)),[10,90],[0,0,0,0,1.5])
    def test_goal_frame_translation_matches_benchmark(self):
        spec=importlib.util.spec_from_file_location('motion',ROOT/'reference/benchmark/motion.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        for yaw in [0,.5,-1.2]:
            for bearing in [0,1,-2]:
                for a,name in enumerate(['LEFT','STRAIGHT','RIGHT']):
                    g=[10*np.cos(yaw+bearing),10*np.sin(yaw+bearing)]
                    expected=m.command_velocity(name,[0,0],g,.5,.5)
                    actual=navigation_intent(a,[10,bearing],[0,0,0,yaw,1.5],yaw,0)
                    np.testing.assert_allclose(actual['velocity_ned_mps'][:2],expected,atol=1e-7)
                    self.assertFalse(actual['hardware_output_enabled'])
    def test_ned_to_body_and_no_hardware_default(self):
        g,s=observation_from_ned([0,0,-1.5],[0,1,0],np.pi/2,[0,10],0)
        np.testing.assert_allclose(g,[10,0],atol=1e-6);np.testing.assert_allclose(s[:3],[1,0,0],atol=1e-6)
        with self.assertRaises(NotImplementedError):ControllerAdapter().send({})
if __name__=='__main__':unittest.main()
