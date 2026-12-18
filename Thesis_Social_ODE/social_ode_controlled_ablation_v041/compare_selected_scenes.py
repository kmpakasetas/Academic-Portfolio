"""Compare scenes where v03-social and v04-full win, using saved model checkpoints.

Run in the original controlled-ablation project folder, next to
analyze_social_ode_predictions.py, controlled_models.py, synthetic_data.py:

 py compare_selected_scenes.py --results results --show

The default cases (seed 43, scenes 12 and 10) were selected from previous CSVs.
NO TRAINING: the saved checkpoints are loaded read-only.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

try:
    from analyze_social_ode_predictions import (
        locate_run, locate_old_run, read_results, infer,
    )
except ImportError as exc:
    raise SystemExit('Place this file NEXT TO analyze_social_ode_predictions.py in the controlled project.') from exc


def scene_geometry(true, scene_zero_based):
    """Metrics from ground-truth Cartesian (not latent) trajectories."""
    x=true[:, scene_zero_based, :, :]
    future=x[5:]
    dif=np.diff(future,axis=0)
    speeds=np.linalg.norm(dif,axis=-1)/0.4
    # Intrinsic curvature proxy: local heading change in degrees.
    turns=[]
    for j in range(x.shape[1]):
        v=dif[:,j,:]
        for k in range(len(v)-1):
            if np.linalg.norm(v[k])>1e-8 and np.linalg.norm(v[k+1])>1e-8:
                cos=np.dot(v[k],v[k+1])/(np.linalg.norm(v[k])*np.linalg.norm(v[k+1]))
                turns.append(np.degrees(np.arccos(np.clip(cos,-1,1))))
    separations=[]
    for timestep in future:
        for a in range(len(timestep)):
            for b in range(a+1,len(timestep)):
                separations.append(float(np.linalg.norm(timestep[a]-timestep[b])))
    return {
        'mean_speed_future':float(np.mean(speeds)),
        'mean_turn_deg_future':float(np.mean(turns)) if turns else float('nan'),
        'min_agent_separation_future':min(separations) if separations else float('nan'),
    }


def main():
    p=argparse.ArgumentParser(description='Inspect paired scene differences in saved Social ODE models')
    p.add_argument('--results',type=Path,default=Path('results'))
    p.add_argument('--baseline-results',type=Path,default=None)
    p.add_argument('--cases',default='43:12,43:10',help='Comma-separated SEED:SCENE pairs, e.g. 43:12,43:10')
    p.add_argument('--show',action='store_true')
    args=p.parse_args()

    pairs=[]
    try:
        for item in args.cases.split(','):
            seed,scene=(int(x) for x in item.strip().split(':'))
            pairs.append((seed,scene))
    except Exception as exc:
        raise SystemExit('Invalid --cases. Use e.g. --cases 43:12,43:10') from exc
    if not pairs:raise SystemExit('No cases requested')

    new_run=locate_run(args.results,'v04-full')
    old_run=locate_old_run(new_run,args.baseline_results)
    config=json.loads((new_run/'study_config.json').read_text(encoding='utf-8'))
    oldconfig=json.loads((old_run/'study_config.json').read_text(encoding='utf-8'))
    for field in ('epochs','train_scenes','test_scenes','agents','step','width'):
        if config.get(field)!=oldconfig.get(field):
            raise ValueError(f'Protocol mismatch: {field}: v03={oldconfig.get(field)} v04={config.get(field)}')
    if config.get('agents')!=3:
        raise ValueError('This plotting layout expects exactly 3 agents per scene')

    ref03=read_results(old_run)
    ref04=read_results(new_run)
    cache={}
    output=new_run/'detailed_prediction_diagnostics'
    output.mkdir(exist_ok=True)
    rows=[]
    fig,axes=plt.subplots(len(pairs),3,figsize=(14.5,5.1*len(pairs)),squeeze=False)
    styles=[('Observed history','--o','#777777'),('Ground truth','-o','#222222'),('v03-social','-o','#1f77b4'),('v04-full','-o','#ff7f0e')]

    for r,(seed,scene) in enumerate(pairs):
        if scene<1 or scene>int(config.get('test_scenes',12)):
            raise ValueError(f'Scene {scene} outside 1..{config.get("test_scenes",12)}')
        for model,run,ref in [('v03-social',old_run,ref03),('v04-full',new_run,ref04)]:
            if (model,seed) not in ref:raise ValueError(f'Missing result for {model} seed {seed}')
            if (model,seed) not in cache:
                error,truth,pred=infer(run,model,seed,config)
                old=ref[(model,seed)]
                if abs(float(error.mean())-float(old['future_ade']))>2e-4:
                    raise ValueError(f'Recovered prediction DOES NOT match saved ADE for {model} seed {seed}')
                if abs(float(error[-1].mean())-float(old['future_fde']))>2e-4:
                    raise ValueError(f'Recovered prediction DOES NOT match saved FDE for {model} seed {seed}')
                cache[(model,seed)]=(error,truth,pred)

        err03,true,p03=cache[('v03-social',seed)]
        err04,_,p04=cache[('v04-full',seed)]
        s=scene-1
        d=float(err04[:,s,:].mean()-err03[:,s,:].mean())
        g=scene_geometry(true,s)
        print(f'\nSeed {seed}, scene {scene}: ΔADE (FULL minus v03)={d:+.5f}; '
              f'mean speed={g["mean_speed_future"]:.3f}; '
              f'mean heading change={g["mean_turn_deg_future"]:.1f}°; '
              f'min agent separation={g["min_agent_separation_future"]:.3f} (synthetic units)')
        for a in range(3):
            ax=axes[r,a]
            hist=true[:6,s,a,:]; future=true[5:,s,a,:]
            curves=[hist,future,p03[:,s,a,:],p04[:,s,a,:]]
            for (label,line,color),points in zip(styles,curves):
                ax.plot(points[:,0],points[:,1],line,color=color,markersize=3.5,
                        linewidth=1.8,label=label)
            ax.plot(hist[-1,0],hist[-1,1],'x',color='red',markersize=9,markeredgewidth=2)
            e3=float(err03[:,s,a].mean()); e4=float(err04[:,s,a].mean())
            ax.set_title(f'Seed {seed}, scene {scene}, agent {a+1}\n'
                         f'ADE: v03 {e3:.4f}, FULL {e4:.4f} (Δ={e4-e3:+.4f})',fontsize=10.5)
            ax.set_xlabel('x');ax.set_ylabel('y');ax.grid(alpha=.25)
            ax.set_aspect('equal', adjustable='datalim')
            rows.append(dict(seed=seed,scene=scene,agent=a+1,v03_ade=e3,v04_ade=e4,
                             delta_ade=e4-e3,v03_fde=float(err03[-1,s,a]),
                             v04_fde=float(err04[-1,s,a]),**g))
    axes[0,0].legend(fontsize=8,loc='best')
    fig.suptitle('Same ground truth, two saved models — contrasting held-out scenes\n'
                 'Δ = v04-full minus v03-social; positive means v03 is better',fontsize=14)
    fig.tight_layout(rect=(0,0,1,.95))
    output_path=output/'contrasting_scenes.png'
    fig.savefig(output_path,dpi=165)
    csv_path=output/'contrasting_scenes_metrics.csv'
    with csv_path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(f'\nSaved: {output_path}\nSaved: {csv_path}')
    if args.show:plt.show()
    else:plt.close(fig)

if __name__=='__main__':main()
