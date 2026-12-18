"""Comparable v0.3 baselines and VAE-based v0.4 social ablations.

All receive history [H,B,N,2] and forecast times [cutoff,..,end], with
outputs [F+1,B,N,2], including exact known cutoff location. No future
positions are passed to models at inference.
"""
from __future__ import annotations
import torch
from torch import nn
from social_model_v03 import MultiAgentField, rk4_fixed


def mlp(n_in: int, n_out: int, width: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in,width),nn.Tanh(),
                         nn.Linear(width,width),nn.Tanh(),nn.Linear(width,n_out))


def solve(field: nn.Module, state: torch.Tensor, times: torch.Tensor,
          step: float, gradient: str) -> torch.Tensor:
    if gradient not in ('direct','adjoint'): raise ValueError('gradient must be direct or adjoint')
    if gradient == 'direct':
        # Explicit differentiable fixed-step RK4; same for both model families.
        return rk4_fixed(field, state, times, step)
    try:
        from torchdiffeq import odeint_adjoint
    except ImportError as e:
        raise RuntimeError('Adjoint requires torchdiffeq; pip install -r requirements.txt') from e
    return odeint_adjoint(field,state,times,method='rk4',options={'step_size':step},
                          adjoint_method='rk4',adjoint_options={'step_size':step})


class V03Forecast(nn.Module):
    """Exact v0.3 vector field; re-trained from last observed position."""
    def __init__(self, social=True, width=48):
        super().__init__()
        self.field=MultiAgentField(width=width,interaction=social)

    def forward(self, history, forecast_times, step=0.2, gradient='direct', sample=True):
        current=history[-1]
        self.field.set_initial_positions(current)
        forecast=solve(self.field,current,forecast_times,step,gradient)
        return forecast, forecast.new_zeros(()), forecast.new_zeros(())


class HistoryEncoder(nn.Module):
    """Spatio-temporal encoder. The VAE is ALWAYS ON for every v0.4 variant."""
    def __init__(self, width=48, latent=16, heads=4, history_count=6,
                 spatial=True, temporal=True):
        super().__init__()
        if width % heads: raise ValueError('width must divide heads')
        self.spatial=spatial
        self.temporal=temporal
        self.history_count=history_count
        self.input_projection=nn.Linear(2,width)
        if spatial:
            self.spatial_attn=nn.MultiheadAttention(width,heads,batch_first=True)
            self.spatial_norm=nn.LayerNorm(width)
        if temporal:
            self.temporal_attn=nn.MultiheadAttention(width,heads,batch_first=True)
            self.temporal_norm=nn.LayerNorm(width)
            self.time_embeddings=nn.Parameter(torch.empty(1,history_count,width))
            nn.init.normal_(self.time_embeddings,std=0.02)
        # Gaussian posterior is retained in EVERY v0.4 ablation.
        self.mu=nn.Linear(width,latent)
        self.logvar=nn.Linear(width,latent)
        self.aggression=nn.Sequential(nn.Linear(width,latent),nn.Sigmoid())

    def forward(self,history):
        if history.ndim!=4 or history.shape[-1]!=2: raise ValueError('history: [T,B,N,2]')
        t,b,n,_=history.shape
        if t!=self.history_count: raise ValueError(f'Expected {self.history_count} history frames, got {t}')
        f=self.input_projection(history.permute(1,0,2,3))  # [B,T,N,D]
        if self.spatial:
            x=f.reshape(b*t,n,-1)
            s,_=self.spatial_attn(x,x,x,need_weights=False)
            f=self.spatial_norm(x+s).reshape(b,t,n,-1)
        temporal=f.permute(0,2,1,3).reshape(b*n,t,-1)
        if self.temporal:
            temporal=temporal+self.time_embeddings[:,:t]
            s,_=self.temporal_attn(temporal,temporal,temporal,need_weights=False)
            temporal=self.temporal_norm(temporal+s)
        rep=temporal.mean(1).reshape(b,n,-1)
        mu=self.mu(rep)
        logvar=self.logvar(rep).clamp(-6,4)
        aggression=0.5+self.aggression(rep)
        return mu,logvar,aggression


class LatentInteractionField(nn.Module):
    """Same latent interaction mechanism as v0.4, but MLP width aligned to 48."""
    def __init__(self, latent=16, width=48, social=True, epsilon=0.30):
        super().__init__()
        self.latent=latent
        self.social=social
        self.epsilon=epsilon
        self.personal=mlp(latent,latent,width)
        if social:self.intensity=mlp(latent*2,latent,width)

    def forward(self,t, augmented):
        z=augmented[...,:self.latent]
        a=augmented[...,self.latent:]
        velocity=self.personal(z)
        n=z.shape[1]
        if self.social and n>1:
            zi=z.unsqueeze(2).expand(-1,-1,n,-1)
            zj=z.unsqueeze(1).expand(-1,n,-1,-1)
            dist=torch.linalg.vector_norm(zi-zj,dim=-1,keepdim=True)
            intensity=0.15*torch.tanh(self.intensity(torch.cat([zi,zj],-1)))
            influence=intensity*a.unsqueeze(2)/(dist+self.epsilon)
            mask=1-torch.eye(n,device=z.device,dtype=z.dtype)[None,:,:,None]
            velocity=velocity+(influence*mask).sum(2)/(n-1)
        return torch.cat([velocity,torch.zeros_like(a)],-1)


class V04Forecast(nn.Module):
    """VAE + latent ODE remain invariant; only selected social/attention parts change."""
    def __init__(self,width=48,latent=16,heads=4,history_count=6,spatial=True,
                 temporal=True,social=True):
        super().__init__()
        self.latent=latent
        self.encoder=HistoryEncoder(width,latent,heads,history_count,spatial,temporal)
        self.field=LatentInteractionField(latent,width,social)
        self.decoder=mlp(latent,2,width)

    def forward(self,history,forecast_times,step=0.2,gradient='direct',sample=True):
        mu,logvar,a=self.encoder(history)
        # VAE reparameterization during training, posterior mean at evaluation.
        z=mu+torch.randn_like(mu)*torch.exp(0.5*logvar) if sample else mu
        augmented=torch.cat([z,a],dim=-1)
        latent_states=solve(self.field,augmented,forecast_times,step,gradient)[...,:self.latent]
        xy=self.decoder(latent_states)
        prediction=history[-1].unsqueeze(0)+xy-xy[:1]
        kl=0.5*(mu.square()+logvar.exp()-1-logvar).mean()
        return prediction,kl,mu.mean()


# These five variants reproduce the v0.4.1 social/spatio-temporal ablation design.
# Critically: NO-VAE DOES NOT EXIST. Every v0.4 model uses a Gaussian VAE encoder.
VARIANTS={
    'v03-none-matched': dict(family='v03',social=False,width=71),
    'v03-social':       dict(family='v03',social=True,width=48),
    'v04-full':         dict(family='v04'),
    'v04-no-ode-social':dict(family='v04',social=False),
    'v04-no-spatial':   dict(family='v04',spatial=False),
    'v04-no-temporal':  dict(family='v04',temporal=False),
    'v04-no-social':    dict(family='v04',spatial=False,social=False),
}


def make_model(name:str, width=48, latent=16, heads=4, history_count=6):
    if name not in VARIANTS: raise ValueError(f'Unknown or prohibited model variant: {name}')
    cfg=dict(VARIANTS[name]); family=cfg.pop('family')
    if family=='v03':return V03Forecast(social=cfg['social'],width=cfg['width'])
    return V04Forecast(width=width,latent=latent,heads=heads,history_count=history_count,**cfg)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
