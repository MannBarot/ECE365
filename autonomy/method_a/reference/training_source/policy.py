"""Adapter for the shared benchmark evaluator: --policy policy:MethodAPolicy."""
import torch
from model import Network
from train import load,HASH

class MethodAPolicy:
    privileged=False
    def __init__(self,env,checkpoint,device='cpu'):
        if env.cfg['_hash']!=HASH:raise ValueError('Wrong task config')
        torch.set_num_threads(2)
        self.device=torch.device(device);self.net=Network().to(self.device);load(checkpoint,self.net)
        self.net.eval()
    def reset(self):pass
    def act(self,obs):return self.net.act(obs,self.device,deterministic=True)[0]
