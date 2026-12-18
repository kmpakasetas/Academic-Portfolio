"""Diagnose WHY v03-social beats v04-full using SAVED model.pt checkpoints.

No training. Recreates the held-out synthetic test scenes from stored run settings
and seeds, then reports per-horizon and per-scene errors. This is NOT a fresh
experiment and does not update model weights.

Windows (run from v0.4.1 project directory):
 py analyze_social_ode_predictions.py --results results --show
If previous v03 controlled run is not automatically found:
 py analyze_social_ode_predictions.py --results results --baseline-results "..\\social_ode_controlled_v04\\results\\RUN_FOLDER" --show
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
from controlled_models import make_model
from synthetic_data import make_dataset

MODELS=('v03-social','v04-full')


def locate_run(path: Path, must_have_model: str | None=None) -> Path:
    path=path.expanduser().resolve()
    if path.is_file():path=path.parent
    if not path.exists():raise FileNotFoundError(f'Cannot find results path: {path}')
    dirs=[path] if (path/'raw_results.csv').is_file() else []
    dirs += [p.parent for p in path.rglob('raw_results.csv')]
    dirs=list(dict.fromkeys(dirs))
    dirs=[d for d in dirs if (d/'study_config.json').is_file()]
    if must_have_model:
        dirs=[d for d in dirs if list(d.glob(f'{must_have_model}/seed_*/model.pt'))]
    if not dirs:raise FileNotFoundError(f'No matching completed run with checkpoints inside: {path}')
    return max(dirs,key=lambda d:(len(list(d.glob('*/seed_*/model.pt'))),
                                   (d/'raw_results.csv').stat().st_mtime))


def locate_old_run(new_run: Path, explicit: Path | None) -> Path:
    if explicit is not None:return locate_run(explicit,'v03-social')
    cfg=json.loads((new_run/'study_config.json').read_text(encoding='utf-8'))
    stored=cfg.get('baseline_results')
    if stored:
        p=Path(stored)
        candidates=([p] if p.is_absolute() else [Path.cwd()/p,new_run.parent.parent/p,new_run/p])
        for candidate in candidates:
            if candidate.exists():
                try:return locate_run(candidate,'v03-social')
                except FileNotFoundError:pass
    raise FileNotFoundError(
        'Cannot locate v03-social model.pt from the reused controlled v0.3 run.\n'
        'Pass --baseline-results "..\\social_ode_controlled_v04\\results\\YOUR_OLD_RUN"\n'
        'NOTE: The ORIGINAL legacy v0.3 run is not comparable; use CONTROLLED v0.3 checkpoints.')


def read_results(run: Path):
    with (run/'raw_results.csv').open(newline='',encoding='utf-8-sig') as f:
        return {(r['model'],int(r['seed'])):r for r in csv.DictReader(f)}


def infer(run: Path, model_name: str, seed: int, config: dict):
    filename=run/model_name/f'seed_{seed}'/'model.pt'
    if not filename.exists():raise FileNotFoundError(f'Missing checkpoint: {filename}')
    try: ckpt=torch.load(filename,map_location='cpu',weights_only=True)
    except TypeError: ckpt=torch.load(filename,map_location='cpu') # Older torch; use only your own checkpoints
    params=ckpt.get('hyperparameters') or {}
    model=make_model(model_name,width=int(params.get('width',config.get('width',48))),
                     latent=int(params.get('latent',config.get('latent',16))),
                     heads=int(params.get('heads',config.get('heads',4))))
    model.load_state_dict(ckpt['model_state_dict'],strict=True)
    model.eval()
    torch.set_num_threads(min(4,torch.get_num_threads()))
    times=torch.linspace(0,4,11)
    (_,train_y),(_,test_y)=make_dataset(int(config.get('train_scenes',48)),
         int(config.get('test_scenes',12)),int(config.get('agents',3)),times,
         float(config.get('step',.2)),seed,torch.device('cpu'))
    with torch.no_grad():
        pred,_,_=model(test_y[:6],times[5:],step=float(config.get('step',.2)),gradient='direct',sample=False)
    errors=torch.linalg.vector_norm(pred[1:]-test_y[6:],dim=-1) # [future=5, scene=12, agent=3]
    return errors.cpu().numpy(),test_y.cpu().numpy(),pred.cpu().numpy()


def export_csv(path: Path,rows: list[dict]):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description='Per-step/per-scene held-out Social ODE diagnosis from saved model.pt')
    parser.add_argument('--results',type=Path,default=Path('results'))
    parser.add_argument('--baseline-results',type=Path,default=None)
    parser.add_argument('--show',action='store_true')
    args=parser.parse_args()
    main_run=locate_run(args.results,'v04-full')
    old_run=locate_old_run(main_run,args.baseline_results)
    cfg=json.loads((main_run/'study_config.json').read_text(encoding='utf-8'))
    old_cfg=json.loads((old_run/'study_config.json').read_text(encoding='utf-8'))
    # Fail loudly if experimental protocol isn't matched.
    for key in ('epochs','train_scenes','test_scenes','agents','step','width'):
        if cfg.get(key)!=old_cfg.get(key):
            raise ValueError(f'Mismatched experiments: {key}: v04={cfg.get(key)}, v03={old_cfg.get(key)}')
    new_records=read_results(main_run)
    old_records=read_results(old_run)
    seeds=sorted(set(s for m,s in new_records if m=='v04-full') &
                 set(s for m,s in old_records if m=='v03-social'))
    if not seeds:raise ValueError('No common seeds for v03-social and v04-full')
    out=main_run/'detailed_prediction_diagnostics'
    out.mkdir(exist_ok=True)
    all_err={}; scene_preds={}; step_rows=[]; agent_rows=[]; scene_rows=[]
    for seed in seeds:
        for model_name,run,rows in [('v03-social',old_run,old_records),('v04-full',main_run,new_records)]:
            errs,true,pred=infer(run,model_name,seed,cfg)
            ref=rows[(model_name,seed)]
            ade,fde=float(errs.mean()),float(errs[-1].mean())
            print(f'{model_name:<12} seed={seed}: recovered ADE={ade:.6f}, FDE={fde:.6f} '
                  f'(original ADE={float(ref["future_ade"]):.6f}, FDE={float(ref["future_fde"]):.6f})')
            if abs(ade-float(ref['future_ade']))>2e-4 or abs(fde-float(ref['future_fde']))>2e-4:
                raise ValueError(f'Checkpoint data mismatch for {model_name} seed={seed}. STOP: wrong checkpoint or dataset.')
            all_err[(model_name,seed)]=errs
            scene_preds[(model_name,seed)]=(true,pred)
            for k,time_s in enumerate([2.4,2.8,3.2,3.6,4.0]):
                step_rows.append(dict(model=model_name,seed=seed,time_s=time_s,
                    mean_error=float(errs[k].mean()),std_agent_scene=float(errs[k].std(ddof=1))))
            for scene in range(errs.shape[1]):
                scene_rows.append(dict(model=model_name,seed=seed,scene=scene+1,
                    ade=float(errs[:,scene,:].mean()),fde=float(errs[-1,scene,:].mean())))
                for agent in range(errs.shape[2]):
                    agent_rows.append(dict(model=model_name,seed=seed,scene=scene+1,agent=agent+1,
                        ade=float(errs[:,scene,agent].mean()),fde=float(errs[-1,scene,agent])))
    export_csv(out/'per_step.csv',step_rows)
    export_csv(out/'per_scene.csv',scene_rows)
    export_csv(out/'per_agent.csv',agent_rows)
    # TIME-RESOLVED HELD-OUT ERROR
    times=np.array([2.4,2.8,3.2,3.6,4.0])
    fig,axes=plt.subplots(1,2,figsize=(13,4.8))
    colors={'v03-social':'#1f77b4','v04-full':'#ff7f0e'}
    means={}
    for model in MODELS:
        vals=np.array([all_err[(model,s)].mean(axis=(1,2)) for s in seeds])
        means[model]=vals.mean(axis=0)
        sd=vals.std(axis=0,ddof=1) if len(seeds)>1 else np.zeros(5)
        for j in range(len(seeds)):
            axes[0].plot(times,vals[j],color=colors[model],alpha=.20,linewidth=1)
        axes[0].plot(times,means[model],'-o',color=colors[model],linewidth=2.6,label=model)
        axes[0].fill_between(times,np.maximum(0,means[model]-sd),means[model]+sd,
                             color=colors[model],alpha=.13)
    axes[0].set(title='ADE per future time step (all held-out scenes)',xlabel='Time (s)',ylabel='Mean displacement error')
    axes[0].legend();axes[0].grid(alpha=.25)
    differences=np.array([all_err[('v04-full',s)].mean(axis=(1,2))-
                          all_err[('v03-social',s)].mean(axis=(1,2)) for s in seeds])
    for i,s in enumerate(seeds):axes[1].plot(times,differences[i],marker='.',alpha=.3,label=f'seed {s}')
    axes[1].plot(times,differences.mean(axis=0),'k-o',linewidth=2.5,label='mean difference')
    axes[1].axhline(0,color='gray',linestyle='--',linewidth=1)
    axes[1].set(title='v04-full minus v03-social: > 0 means v03 is better',xlabel='Time (s)',ylabel='Difference in mean error')
    axes[1].grid(alpha=.25);axes[1].legend(fontsize=8)
    fig.suptitle('Controlled Social ODE — test error vs prediction horizon')
    fig.tight_layout();fig.savefig(out/'ade_per_future_step.png',dpi=170)
    # PAIRED COMPARISON PER SCENE
    paired=[]
    for seed in seeds:
        v3=all_err[('v03-social',seed)]
        v4=all_err[('v04-full',seed)]
        for scene in range(v3.shape[1]):
            paired.append(dict(seed=seed,scene=scene+1,
                    v03_ade=float(v3[:,scene,:].mean()),v04_ade=float(v4[:,scene,:].mean()),
                    delta_ade=float(v4[:,scene,:].mean()-v3[:,scene,:].mean()),
                    v03_fde=float(v3[-1,scene,:].mean()),v04_fde=float(v4[-1,scene,:].mean()),
                    delta_fde=float(v4[-1,scene,:].mean()-v3[-1,scene,:].mean())))
    paired.sort(key=lambda r:r['delta_ade'],reverse=True)
    export_csv(out/'paired_scene_differences.csv',paired)
    print('\nTop 5 scenes where FULL is worse (v04 ADE - v03 ADE):')
    for d in paired[:5]: print(f"  seed {d['seed']} scene {d['scene']}: "
                               f"v03={d['v03_ade']:.5f}, v04={d['v04_ade']:.5f}, delta={d['delta_ade']:+.5f}")
    chosen=paired[0]
    seed,scene=chosen['seed'],chosen['scene']-1
    gt,p3=scene_preds[('v03-social',seed)]
    _,p4=scene_preds[('v04-full',seed)]
    fig2,axes2=plt.subplots(1,gt.shape[2],figsize=(13,4.4))
    axes2=np.atleast_1d(axes2)
    for agent,ax in enumerate(axes2):
        h=gt[:6,scene,agent];f=gt[5:,scene,agent]
        ax.plot(h[:,0],h[:,1],'--',color='gray',marker='o',markersize=3,label='Observed history')
        ax.plot(f[:,0],f[:,1],'-o',color='black',markersize=3,label='Ground truth')
        ax.plot(p3[:,scene,agent,0],p3[:,scene,agent,1],'-o',markersize=3,color=colors['v03-social'],label='v03-social')
        ax.plot(p4[:,scene,agent,0],p4[:,scene,agent,1],'-o',markersize=3,color=colors['v04-full'],label='v04-full')
        ax.scatter([h[-1,0]],[h[-1,1]],marker='x',s=70,color='red',zorder=8)
        ax.set(title=f'Agent {agent+1}',xlabel='x',ylabel='y');ax.axis('equal');ax.grid(alpha=.2)
    axes2[0].legend(fontsize=8)
    fig2.suptitle(f'Largest v04-v03 ADE gap: seed {seed}, held-out scene {scene+1} (NOT a representative scene)')
    fig2.tight_layout();fig2.savefig(out/'worst_scene_trajectories.png',dpi=170)
    print(f'\nSaved: {out}\n  ade_per_future_step.png\n  worst_scene_trajectories.png'
          '\n  per_step.csv\n  per_scene.csv\n  per_agent.csv\n  paired_scene_differences.csv')
    if args.show:plt.show()
    else:plt.close('all')

if __name__=='__main__':main()
