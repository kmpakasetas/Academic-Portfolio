"""Controlled VAE-preserving social ablation: reuse controlled v0.3 results.

Examples:
  py benchmark.py --epochs 180 --seeds 42,43,44 --gradient direct --baseline-results "../social_ode_controlled_v04/results/<previous_run>/raw_results.csv"
  py benchmark.py --epochs 2 --seeds 42 --models v04-full
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
from controlled_models import make_model,VARIANTS,parameter_count
from synthetic_data import make_dataset

DEFAULT_MODELS='v04-full,v04-no-ode-social,v04-no-spatial,v04-no-temporal,v04-no-social'
BASELINE_MODELS=('v03-none-matched','v03-social')


def parse_args(argv=None):
    p=argparse.ArgumentParser(description='VAE-preserving v0.4 social/spatial/temporal ablation with matched v0.3 baselines')
    p.add_argument('--epochs',type=int,default=180)
    p.add_argument('--seeds',default='42,43,44')
    p.add_argument('--models',default=DEFAULT_MODELS,help='Models to TRAIN. Default: only five v0.4 ablations')
    p.add_argument('--baseline-results',type=Path,default=None,help='Existing CONTROLLED v0.3 raw_results.csv (or its result folder); reuse results, DO NOT retrain v0.3')
    p.add_argument('--gradient',choices=['direct','adjoint'],default='direct')
    p.add_argument('--train-scenes',type=int,default=48)
    p.add_argument('--test-scenes',type=int,default=12)
    p.add_argument('--agents',type=int,default=3)
    p.add_argument('--lr',type=float,default=0.003)
    p.add_argument('--step',type=float,default=0.2)
    p.add_argument('--width',type=int,default=48)
    p.add_argument('--latent',type=int,default=16)
    p.add_argument('--heads',type=int,default=4)
    p.add_argument('--kl-weight',type=float,default=0.001)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--output',type=Path,default=None)
    p.add_argument('--threads',type=int,default=4)
    return p.parse_args(argv)


def validate(a):
    names=[s.strip() for s in a.models.split(',') if s.strip()]
    seeds=[int(s.strip()) for s in a.seeds.split(',') if s.strip()]
    if not names or not seeds or len(set(names))!=len(names) or len(set(seeds))!=len(seeds):
        raise ValueError('Supply unique nonempty models and seeds')
    if any(s not in VARIANTS for s in names): raise ValueError('Unknown variant; run --help')
    if min(a.epochs,a.train_scenes,a.test_scenes,a.agents,a.threads)<1: raise ValueError('counts must be positive')
    if a.agents<2 or a.width<4 or a.latent<2 or a.width%a.heads or a.lr<=0 or a.step<=0 or a.kl_weight<0:
        raise ValueError('Invalid hyperparameters')
    if not math.isclose(0.4/a.step,round(0.4/a.step),abs_tol=1e-6):
        raise ValueError('--step must exactly divide 0.4s')
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    return names,seeds


def load_existing_baselines(a,seeds):
    """Reuse only paired v0.3 baselines from the OLD controlled-v0.4 experiment.

    Reject legacy v0.3 runs, changed experimental settings, missing seeds and
    incomplete results rather than silently generating misleading charts.
    """
    if a.baseline_results is None:
        return []
    path=a.baseline_results
    if path.is_dir():
        path=path/'raw_results.csv'
    if not path.is_file():
        raise FileNotFoundError(f'Could not find existing controlled baseline CSV: {path}')
    config_path=path.parent/'study_config.json'
    if not config_path.is_file():
        raise ValueError(f'Missing study_config.json beside {path}; cannot verify fair comparison. Use the completed controlled-v0.4 experiment, not original v0.3.')
    cfg=json.loads(config_path.read_text(encoding='utf-8'))
    expected={
      'epochs':a.epochs,'gradient':a.gradient,'train_scenes':a.train_scenes,
      'test_scenes':a.test_scenes,'agents':a.agents,'lr':a.lr,
      'step':a.step,'width':a.width,
      'history_times_s':[0,.4,.8,1.2,1.6,2.0],
      'future_times_s':[2.4,2.8,3.2,3.6,4.0],
      'forecast_anchor_s':2.0,'data_generator':'unmodified v0.3 generator',
    }
    for key,val in expected.items():
        actual=cfg.get(key)
        if isinstance(val,float) and isinstance(actual,(int,float)):
            match=math.isclose(val,actual,abs_tol=1e-9,rel_tol=1e-9)
        else:
            match=(actual==val)
        if not match:
            raise ValueError(f'Incompatible existing baseline settings: {key}: existing={actual!r}, requested={val!r}. Do not combine these runs.')
    old_seeds=[int(s.strip()) for s in str(cfg.get('seeds','')).split(',') if s.strip()]
    if not set(seeds).issubset(old_seeds):
        raise ValueError(f'Existing controlled run seeds {old_seeds} do not cover requested seeds {seeds}')
    with path.open(newline='',encoding='utf-8-sig') as file:
        records=list(csv.DictReader(file))
    baseline=[]
    for model in BASELINE_MODELS:
        for seed in seeds:
            matches=[row for row in records if row.get('model')==model and row.get('seed')==str(seed)]
            if len(matches)!=1:
                raise ValueError(f'Expected exactly one complete existing result for {model} seed {seed}; found {len(matches)}')
            row=matches[0]
            if int(row['epochs'])!=a.epochs:
                raise ValueError(f'Existing {model} seed {seed} has {row["epochs"]} epochs, expected {a.epochs}')
            result=dict(model=model,seed=seed,epochs=int(row['epochs']),parameters=int(row['parameters']),
                        future_ade=float(row['future_ade']),future_fde=float(row['future_fde']),
                        train_seconds=float(row['train_seconds']),last_train_future_mse=float(row['last_train_future_mse']),
                        last_vae_kl=float(row['last_vae_kl']))
            if not all(math.isfinite(result[x]) for x in ('future_ade','future_fde')):
                raise ValueError(f'Non-finite baseline metrics for {model}, seed {seed}')
            expected_count=parameter_count(make_model(model,width=a.width,latent=a.latent,heads=a.heads))
            if result['parameters']!=expected_count:
                raise ValueError(f'Baseline architecture parameter mismatch for {model}: {result["parameters"]} vs {expected_count}')
            baseline.append(result)
    print(f'Reusing {len(baseline)} existing v0.3 baseline results from {path} (NO training).',flush=True)
    return baseline


def get_data(a,seed,device):
    # EXACT same v0.3 source & dynamics; sample at every 0.4 s, integrate with dt=0.2.
    full_times=torch.linspace(0,4,11,device=device)
    (x0,y_train),(test_x0,y_test)=make_dataset(a.train_scenes,a.test_scenes,
                                 a.agents,full_times,a.step,seed,device)
    # 0,0.4,...2.0 history. 2.4,..,4.0 forecast. Both families trained ONLY on future.
    history_count=6
    forecast_times=full_times[history_count-1:]
    return y_train,y_test,forecast_times,full_times


def evaluate(pred,truth):
    if pred.shape!=truth.shape:raise RuntimeError(f'Bad shape {pred.shape} vs {truth.shape}')
    d=torch.linalg.vector_norm(pred[1:]-truth[1:],dim=-1)
    return float(d.mean()),float(d[-1].mean())


def single_run(a,name,seed,train_y,test_y,forecast_times,device,outdir):
    # For a given seed every architecture sees identical data; initialization seed reset.
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if device.type=='cuda':torch.cuda.manual_seed_all(seed)
    model=make_model(name,width=a.width,latent=a.latent,heads=a.heads).to(device)
    optim=torch.optim.Adam(model.parameters(),lr=a.lr)
    train_history=train_y[:6]
    train_truth=train_y[5:]
    test_history=test_y[:6]
    test_truth=test_y[5:]
    counts=parameter_count(model)
    losses=[]
    started=time.perf_counter()
    for epoch in range(1,a.epochs+1):
        model.train();optim.zero_grad(set_to_none=True)
        pred,kl,_=model(train_history,forecast_times,step=a.step,gradient=a.gradient,sample=True)
        if pred.shape!=train_truth.shape:raise RuntimeError('Train shape mismatch')
        future_mse=(pred[1:]-train_truth[1:]).square().mean()
        # All v0.4 ablations include VAE + KL; v0.3 baselines have no encoder/KL.
        loss=future_mse+a.kl_weight*kl
        if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite loss for {name},seed {seed}; lower --lr')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=10)
        optim.step()
        losses.append([epoch,float(loss.detach()),float(future_mse.detach()),float(kl.detach())])
        if epoch==1 or epoch==a.epochs or epoch%max(1,a.epochs//5)==0:
            print(f'  {name:<22} seed={seed} epoch {epoch:>4}/{a.epochs} futureMSE={losses[-1][2]:.6f}',flush=True)
    if device.type=='cuda':torch.cuda.synchronize(device)
    elapsed=time.perf_counter()-started
    model.eval()
    with torch.no_grad():
        # Evaluation is deterministic and uses ONLY the observed first 6 frames.
        predicted,_,_=model(test_history,forecast_times,step=a.step,gradient='direct',sample=False)
        ade,fde=evaluate(predicted,test_truth)
    outdir.mkdir(parents=True,exist_ok=True)
    with (outdir/'training.csv').open('w',newline='',encoding='utf-8') as f:
        wr=csv.writer(f);wr.writerow(['epoch','loss','future_mse','vae_kl']);wr.writerows(losses)
    with (outdir/'example_scene.csv').open('w',newline='',encoding='utf-8') as f:
        wr=csv.writer(f);wr.writerow(['time_s','agent','true_x','true_y','pred_x','pred_y'])
        for ti,t in enumerate(forecast_times):
            for agent in range(a.agents):
                actual=test_truth[ti,0,agent].detach().cpu().tolist()
                estimate=predicted[ti,0,agent].detach().cpu().tolist()
                wr.writerow([float(t),agent+1,*actual,*estimate])
    result=dict(model=name,seed=seed,epochs=a.epochs,parameters=counts,
                future_ade=ade,future_fde=fde,train_seconds=elapsed,
                last_train_future_mse=losses[-1][2],last_vae_kl=losses[-1][3])
    (outdir/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    torch.save({'model_name':name,'seed':seed,'model_state_dict':model.state_dict(),
                'hyperparameters':dict(width=a.width,latent=a.latent,heads=a.heads)},outdir/'model.pt')
    print(f'  >>> {name} seed {seed}: ADE={ade:.5f}, FDE={fde:.5f}, params={counts:,}, time={elapsed:.1f}s',flush=True)
    return result


def summary_and_plots(rows,output):
    fields=['model','seed','epochs','parameters','future_ade','future_fde','train_seconds',
            'last_train_future_mse','last_vae_kl']
    with (output/'raw_results.csv').open('w',newline='',encoding='utf-8') as f:
        wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows(rows)
    names=list(dict.fromkeys(r['model'] for r in rows))
    stats=[]
    for name in names:
        subset=[r for r in rows if r['model']==name]
        ade=np.array([r['future_ade'] for r in subset]);fde=np.array([r['future_fde'] for r in subset]);
        stats.append(dict(model=name,n_seeds=len(subset),parameters=subset[0]['parameters'],
                          ade_mean=float(ade.mean()),ade_std=float(ade.std(ddof=1)) if len(ade)>1 else float('nan'),
                          fde_mean=float(fde.mean()),fde_std=float(fde.std(ddof=1)) if len(fde)>1 else float('nan')))
    with (output/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        wr=csv.DictWriter(f,fieldnames=list(stats[0]));wr.writeheader();wr.writerows(stats)
    # Optional plotting without introducing mandatory matplotlib import for training.
    try:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(max(12,2*len(names)),5.2))
        for ax,metric,label in zip(axes,['ade','fde'],['Held-out Future ADE','Held-out Future FDE']):
            values=[s[f'{metric}_mean'] for s in stats]
            errs=[s[f'{metric}_std'] if math.isfinite(s[f'{metric}_std']) else 0 for s in stats]
            ax.bar(range(len(names)),values,yerr=errs,capsize=5)
            ax.set_xticks(range(len(names)));ax.set_xticklabels(names,rotation=35,ha='right')
            ax.set_ylabel('Synthetic distance (lower is better)');ax.set_title(label)
            ax.grid(alpha=.2,axis='y')
        fig.suptitle('Controlled comparison: v0.3 reused; v0.4 ablations newly trained')
        fig.tight_layout();fig.savefig(output/'comparison.png',dpi=160);plt.close(fig)
        # Additional graph: exactly the FIVE original v0.4.1 ablation variants,
        # but retrained under the shared v0.3/v0.4 protocol.
        v04_order=['v04-full','v04-no-ode-social','v04-no-spatial','v04-no-temporal','v04-no-social']
        v04_stats=[next((r for r in stats if r['model']==n),None) for n in v04_order]
        v04_stats=[r for r in v04_stats if r is not None]
        if v04_stats:
            fig,axes=plt.subplots(1,2,figsize=(14,5.3))
            for ax,metric,label in zip(axes,['ade','fde'],['Held-out Future ADE','Held-out Future FDE']):
                values=[r[f'{metric}_mean'] for r in v04_stats]
                errors=[r[f'{metric}_std'] if math.isfinite(r[f'{metric}_std']) else 0 for r in v04_stats]
                labels=[r['model'].removeprefix('v04-') for r in v04_stats]
                ax.bar(range(len(labels)),values,yerr=errors,capsize=5)
                ax.set_xticks(range(len(labels)));ax.set_xticklabels(labels,rotation=30,ha='right')
                ax.set_ylabel('Synthetic distance (lower is better)');ax.set_title(label)
                ax.grid(alpha=.2,axis='y')
            fig.suptitle('Controlled v0.4.1 ablation — VAE ON in all variants')
            fig.tight_layout();fig.savefig(output/'v04_ablation.png',dpi=160);plt.close(fig)
        fig,ax=plt.subplots(figsize=(9,4.7))
        for name in names:
            vals=sorted((r['seed'],r['future_ade']) for r in rows if r['model']==name)
            ax.plot([s for s,_ in vals],[v for _,v in vals],marker='o',label=name)
        ax.set(xlabel='Paired random seed',ylabel='Held-out Future ADE',title='Same held-out scenes for each variant within seed')
        ax.grid(alpha=.25);ax.legend(fontsize=8)
        fig.tight_layout();fig.savefig(output/'paired_ade.png',dpi=160);plt.close(fig)
    except ImportError:
        print('Matplotlib missing: CSV metrics saved, plots skipped.')
    print('\n=== HELD-OUT TEST SUMMARY (MEAN +/- SAMPLE STD) ===')
    for s in stats:
        print(f"{s['model']:<23} params={s['parameters']:>8,}  ADE={s['ade_mean']:.5f} +/- {s['ade_std']:.5f}  FDE={s['fde_mean']:.5f} +/- {s['fde_std']:.5f}")
    return stats


def run(a):
    names,seeds=validate(a)
    if a.baseline_results and any(n in BASELINE_MODELS for n in names):
        raise ValueError('Do not train v0.3 when --baseline-results is supplied. Remove v03 models from --models.')
    torch.set_num_threads(a.threads)
    device=torch.device(a.device)
    if a.output is None:
        stem='-'.join(map(str,seeds))
        digest=hashlib.sha1((','.join(names)+str(a.baseline_results)).encode()).hexdigest()[:7]
        output=Path('results')/f'controlled_{a.gradient}_ep{a.epochs}_s{stem}_{digest}'
    else:output=a.output
    output.mkdir(parents=True,exist_ok=True)
    config=vars(a).copy();config['output']=str(output);config['baseline_results']=str(a.baseline_results) if a.baseline_results else None
    config.update({'history_times_s':[0,.4,.8,1.2,1.6,2.0],
                   'future_times_s':[2.4,2.8,3.2,3.6,4.0],
                   'forecast_anchor_s':2.0,'data_generator':'unmodified v0.3 generator',
                   'forecast_loss':'future XY MSE at 2.4-4.0, KL only on VAE variants',
                   'fixed_components_v04':['Gaussian VAE posterior (mu, logvar)', 'reparameterization', 'KL regularization', '16D latent state','latent ODE decoder'],
                   'limitations':'V0.3 uses last observation and lacks VAE; all v0.4 ablations retain VAE. Architecture sizes and training objectives (KL) differ.'})
    (output/'study_config.json').write_text(json.dumps(config,indent=2,ensure_ascii=False),encoding='utf-8')
    rows=load_existing_baselines(a,seeds)
    print(f'Training only {len(names)} v0.4 models x {len(seeds)} seeds x {a.epochs} epochs; reused v0.3 baselines: {len(rows)}',flush=True)
    for seed in seeds:
        train,test,times,_=get_data(a,seed,device)
        for name in names:
            rows.append(single_run(a,name,seed,train,test,times,device,output/name/f'seed_{seed}'))
            # Checkpoint aggregate progress after every run.
            with (output/'partial_results.json').open('w',encoding='utf-8') as f:json.dump(rows,f,indent=2)
    summary_and_plots(rows,output)
    print(f'\nFiles at: {output.resolve()}')
    return rows

if __name__=='__main__':run(parse_args())
