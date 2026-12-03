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


def gae(rewards, values, bootstrap, gamma=.997, lam=.95):
    """One complete episode. bootstrap=0 for termination; V(final_obs) for timeout."""
    adv=np.zeros(len(rewards),np.float32); carry=0.
    for t in reversed(range(len(rewards))):
        nxt=bootstrap if t==len(rewards)-1 else values[t+1]
        delta=rewards[t]+gamma*nxt-values[t]
        carry=delta+gamma*lam*carry
        adv[t]=carry
    return adv,adv+np.asarray(values,np.float32)


def update(net, optimizer, episodes, steps, cfg, device):
    low=np.concatenate([e['low'] for e in episodes])
    action=np.concatenate([e['action'] for e in episodes]); old=np.concatenate([e['logp'] for e in episodes])
    adv=np.concatenate([e['adv'] for e in episodes]); ret=np.concatenate([e['return'] for e in episodes])
    adv=(adv-adv.mean())/(adv.std()+1e-8)
    lr=cfg['lr_start']+(cfg['lr_end']-cfg['lr_start'])*min(1,max(0,(steps-cfg.get('lr_origin',0))/(cfg['total_steps']-cfg.get('lr_origin',0))))
    for g in optimizer.param_groups:g['lr']=lr
    stats=[]; stop=False
    for epoch in range(cfg['n_epochs']):
        for ids in np.array_split(np.random.permutation(len(adv)),int(np.ceil(len(adv)/cfg['batch_size']))):
            x=torch.as_tensor(image_batch(episodes,ids),device=device); z=torch.as_tensor(low[ids],device=device)
            a=torch.as_tensor(action[ids],device=device); o=torch.as_tensor(old[ids],device=device)
            at=torch.as_tensor(adv[ids],device=device); rt=torch.as_tensor(ret[ids],device=device)
            logits,val=net(x,z); dist=Categorical(logits=logits); logp=dist.log_prob(a)
            logratio=logp-o; ratio=logratio.exp(); kl=((ratio-1)-logratio).mean()
            if not torch.isfinite(kl):raise FloatingPointError('Nonfinite PPO KL')
            if kl.item()>1.5*cfg['target_kl']:stop=True;break
            pi=-torch.minimum(at*ratio,at*ratio.clamp(1-cfg['clip'],1+cfg['clip'])).mean()
            vf=(val-rt).square().mean(); entropy=dist.entropy().mean()
            loss=pi+cfg['vf_coef']*vf-cfg['ent_coef']*entropy
            optimizer.zero_grad();loss.backward()
            grad=nn.utils.clip_grad_norm_(net.parameters(),cfg['max_grad_norm'],error_if_nonfinite=True)
            optimizer.step()
            stats.append([pi.item(),vf.item(),entropy.item(),kl.item(),float(((ratio-1).abs()>cfg['clip']).float().mean()),float(grad)])
        if stop:break
    means=np.mean(stats,axis=0).tolist() if stats else [None]*6
    values=np.concatenate([e['value'] for e in episodes]); variance=float(np.var(ret))
    return dict(zip(['policy_loss','value_loss','entropy','approx_kl','clip_fraction','grad_norm'],means)) | {
        'learning_rate':lr,'optimizer_steps':len(stats),'rollout_steps':len(adv),'episodes':len(episodes),
        'kl_early_stop':stop,'explained_variance':None if variance<1e-10 else float(1-np.var(ret-values)/variance)}


def image_batch(episodes, ids):
    """Gather only one minibatch; preserve concatenation order exactly."""
    ids=np.asarray(ids)
    result=np.empty((len(ids),*episodes[0]['image'].shape[1:]),dtype=episodes[0]['image'].dtype)
    offset=0
    for episode in episodes:
        n=len(episode['image']);mask=(ids>=offset)&(ids<offset+n)
        if mask.any():result[mask]=episode['image'][ids[mask]-offset]
        offset+=n
    if np.any(ids<0) or np.any(ids>=offset):raise IndexError('Minibatch index out of bounds')
    return result
