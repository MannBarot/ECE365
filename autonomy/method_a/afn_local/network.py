"""Public-observation-only actor/critic and full-episode PPO math."""
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


def encode(obs):
    # No access to info, geometry, absolute position or depth_gt.
    d, b = obs['goal']
    vx, vy, vz, yaw, altitude = obs['state']
    low = np.array([d/40, np.sin(b), np.cos(b), vx/.5, vy/.5, vz/1.5,
                    np.sin(yaw), np.cos(yaw), (altitude-1.5)/1.5], np.float32)
    depth = np.asarray(obs['depth_est'], np.float32)
    if depth.shape != (3,126,224) or not np.isfinite(depth).all() or not np.isfinite(low).all():
        raise ValueError('Invalid policy observation')
    return depth, low


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        # Preserve more spatial detail than an initial stride-4 NatureCNN.
        self.image = nn.Sequential(nn.Conv2d(3,32,5,2,2),nn.ReLU(),
            nn.Conv2d(32,64,3,2,1),nn.ReLU(),nn.Conv2d(64,64,3,1,1),nn.ReLU(),
            nn.AdaptiveAvgPool2d((8,14)),nn.Flatten(),nn.Linear(64*8*14,256),nn.ReLU())
        self.low = nn.Sequential(nn.Linear(9,64),nn.Tanh())
        self.actor = nn.Sequential(nn.Linear(320,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,3))
        self.critic = nn.Sequential(nn.Linear(320,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,1))
        nn.init.orthogonal_(self.actor[-1].weight, .01)
        nn.init.zeros_(self.actor[-1].bias)

    def forward(self, image, low):
        features=torch.cat((self.image(image),self.low(low)),dim=1)
        return self.actor(features),self.critic(features).squeeze(-1)

    @torch.no_grad()
    def act(self, obs, device, deterministic=False):
        image,low=encode(obs)
        logits,value=self(torch.from_numpy(image[None]).to(device),torch.from_numpy(low[None]).to(device))
        dist=Categorical(logits=logits)
        action=logits.argmax(-1) if deterministic else dist.sample()
        return int(action.item()),float(dist.log_prob(action).item()),float(value.item()),dist.probs[0].cpu().numpy()

