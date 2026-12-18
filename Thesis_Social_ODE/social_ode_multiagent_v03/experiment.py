"""Train/evaluate v0.3 multi-agent neural ODE against synthetic ground truth.

Usage: py experiment.py --interaction social --gradient adjoint
       py experiment.py --interaction none   --gradient adjoint
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from social_model import MultiAgentField, integrate
from synthetic_data import make_dataset


def arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Multi-agent Social Neural ODE educational prototype (not full ECCV model)')
    p.add_argument('--interaction', choices=['social','none'], default='social')
    p.add_argument('--gradient', choices=['adjoint','direct'], default='adjoint')
    p.add_argument('--epochs', type=int, default=180)
    p.add_argument('--train-scenes', type=int, default=48)
    p.add_argument('--test-scenes', type=int, default=12)
    p.add_argument('--agents', type=int, default=3)
    p.add_argument('--hidden', type=int, default=48)
    p.add_argument('--lr', type=float, default=0.003)
    p.add_argument('--step', type=float, default=0.2)
    p.add_argument('--train-until', type=float, default=2.4)
    p.add_argument('--eval-until', type=float, default=4.0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    p.add_argument('--output', type=Path, default=None)
    return p.parse_args()


def validate(args: argparse.Namespace) -> None:
    for key in ('epochs','train_scenes','test_scenes'):
        if getattr(args,key) < 1: raise ValueError(f'--{key.replace("_","-")} must be positive')
    if args.agents < 2: raise ValueError('--agents must be >= 2')
    if args.hidden < 4 or args.lr <= 0 or args.step <= 0: raise ValueError('Invalid hidden/lr/step')
    if not (0 < args.train_until < args.eval_until): raise ValueError('Require 0 < train-until < eval-until')
    for end in (args.train_until,args.eval_until):
        if not math.isclose(end/args.step,round(end/args.step),abs_tol=1e-5):
            raise ValueError('Time horizons must be divisible by --step')


def as_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy()


def metrics_for(pred: torch.Tensor, truth: torch.Tensor, times: torch.Tensor, cutoff: float) -> dict:
    # Tensor shapes: [T, B_scenes, N_agents, xy]. Exclude the cutoff itself.
    distances = torch.linalg.vector_norm(pred-truth, dim=-1)
    future = times > cutoff + 1e-6
    observed = times <= cutoff + 1e-6
    if not future.any(): raise ValueError('No future timestamps')
    return {
        'heldout_observed_ade':float(distances[observed].mean().item()),
        'future_ade':float(distances[future].mean().item()),
        'future_fde':float(distances[-1].mean().item()),
        'per_agent_future_ade': [float(z) for z in distances[future].mean(dim=(0,1)).cpu().tolist()],
    }


def draw_plots(output: Path, t: np.ndarray, actual: np.ndarray, predicted: np.ndarray,
               losses: list[float], cutoff: float) -> None:
    # Display only held-out scene 0, never an example used in training.
    fig, (ax1,ax2)=plt.subplots(1,2,figsize=(13,5))
    palette=plt.cm.tab10(np.linspace(0,1,actual.shape[1]))
    for i,color in enumerate(palette):
        ax1.plot(actual[:,i,0],actual[:,i,1],color=color,linewidth=2.2,label=f'Agent {i+1} true')
        ax1.plot(predicted[:,i,0],predicted[:,i,1],color=color,linestyle='--',linewidth=1.9,label=f'Agent {i+1} predicted')
        ax1.scatter([actual[0,i,0]],[actual[0,i,1]],color=color,s=34,marker='o')
    ax1.axis('equal'); ax1.grid(alpha=.25)
    ax1.set(xlabel='x (synthetic units)',ylabel='y (synthetic units)',title='Held-out scene: all agents')
    ax1.legend(fontsize=8,ncol=2)
    for i,color in enumerate(palette):
        dist=np.linalg.norm(predicted[:,i,:]-actual[:,i,:],axis=-1)
        ax2.plot(t,dist,color=color,label=f'Agent {i+1}')
    ax2.axvline(cutoff,color='gray',linestyle=':',label='Training time limit')
    ax2.set(xlabel='Time (s)',ylabel='Position error (synthetic units)',title='Error vs time, held-out scene')
    ax2.grid(alpha=.25); ax2.legend()
    fig.suptitle('v0.3 Multi-Agent Social Neural ODE — held-out scene')
    fig.tight_layout(); fig.savefig(output/'trajectories.png',dpi=170); plt.close(fig)

    fig,ax=plt.subplots(figsize=(7,4)); ax.plot(np.arange(1,len(losses)+1),losses)
    ax.set_yscale('log'); ax.grid(alpha=.25)
    ax.set(xlabel='Epoch',ylabel='Train MSE',title='Training loss (all agents, all train scenes)')
    fig.tight_layout(); fig.savefig(output/'training_loss.png',dpi=170); plt.close(fig)


def run(args: argparse.Namespace) -> dict:
    validate(args)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; use --device cpu')
    output=args.output or Path('results') / f'{args.interaction}_{args.gradient}'
    output.mkdir(parents=True,exist_ok=True)
    n_eval=round(args.eval_until/args.step)
    n_train=round(args.train_until/args.step)
    eval_t=torch.linspace(0,args.eval_until,n_eval+1,device=device)
    train_t=eval_t[:n_train+1]
    # SAME synthetic scenes for both social/no-social runs (same seed/config).
    (train_x0,train_full),(test_x0,test_full)=make_dataset(args.train_scenes,args.test_scenes,
                args.agents,eval_t,args.step,args.seed,device)
    train_target=train_full[:n_train+1]
    field=MultiAgentField(width=args.hidden,interaction=args.interaction=='social').to(device)
    optimizer=torch.optim.Adam(field.parameters(),lr=args.lr)
    print(f'v0.3 | {args.interaction.upper()} | {args.gradient.upper()} | {device}',flush=True)
    print(f'{args.train_scenes} training scenes, {args.test_scenes} HELD-OUT scenes, '
          f'{args.agents} agents/scene; train 0-{args.train_until}s; test until {args.eval_until}s',flush=True)
    losses=[]
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats(device); torch.cuda.synchronize(device)
    started=time.perf_counter()
    for epoch in range(1,args.epochs+1):
        optimizer.zero_grad(set_to_none=True)
        forecast=integrate(field,train_x0,train_t,args.gradient,args.step)
        loss=torch.mean((forecast-train_target)**2)
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss; try smaller --lr')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(field.parameters(),max_norm=10)
        optimizer.step()
        losses.append(float(loss.detach().item()))
        if epoch == 1 or epoch % max(1,args.epochs//10)==0 or epoch==args.epochs:
            print(f'Epoch {epoch:4d}/{args.epochs} | Train MSE={losses[-1]:.7f}',flush=True)
    if device.type=='cuda': torch.cuda.synchronize(device)
    elapsed=time.perf_counter()-started
    memory=(torch.cuda.max_memory_allocated(device)/1024**2) if device.type=='cuda' else None
    field.eval()
    with torch.no_grad():
        # No truth fed to predictor; known initial state only.
        test_pred=integrate(field,test_x0,eval_t,'direct',args.step)
    metrics=metrics_for(test_pred,test_full,eval_t,args.train_until)
    metrics.update({'method':args.interaction,'gradient':args.gradient,
                    'train_seconds':round(elapsed,3),'peak_gpu_mb':round(memory,3) if memory is not None else None,
                    'final_train_mse':losses[-1], 'train_scenes':args.train_scenes,'test_scenes':args.test_scenes,
                    'agents':args.agents,'epochs':args.epochs,'seed':args.seed,'step':args.step,
                    'train_until':args.train_until,'eval_until':args.eval_until,
                    'units':'synthetic positions, NOT meters',
                    'scope':'Simplified 2D social ODE, no Transformer encoder/VAE; NOT paper reproduction'})
    with (output/'metrics.json').open('w',encoding='utf-8') as f:
        json.dump(metrics,f,indent=2,ensure_ascii=False)
    torch.save({'state_dict':field.state_dict(),'social':field.interaction,'hidden':args.hidden,
                'seed':args.seed},output/'model_weights.pt')
    t=as_numpy(eval_t); actual=as_numpy(test_full[:,0]); forecast=as_numpy(test_pred[:,0]);
    draw_plots(output,t,actual,forecast,losses,args.train_until)
    with (output/'heldout_scene0.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f)
        writer.writerow(['time_s','agent_id','true_x','true_y','pred_x','pred_y','distance_error'])
        for it,timepoint in enumerate(t):
            for agent in range(args.agents):
                tr=actual[it,agent]; pr=forecast[it,agent]
                writer.writerow([float(timepoint),agent+1,*map(float,tr),*map(float,pr),
                                 float(np.linalg.norm(tr-pr))])
    print('\nCompleted!',flush=True)
    print(f'Training seconds: {elapsed:.2f}',flush=True)
    print(f'HELD-OUT future ADE: {metrics["future_ade"]:.5f} synthetic units',flush=True)
    print(f'HELD-OUT future FDE: {metrics["future_fde"]:.5f} synthetic units',flush=True)
    print(f'Output: {output.resolve()}',flush=True)
    return metrics


if __name__=='__main__':
    run(arguments())
