"""Controlled ablation: no-social vs learned social interaction, same data/seed."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment import run


def main():
    p=argparse.ArgumentParser(description='Social vs no-social ablation with held-out trajectories')
    p.add_argument('--gradient',choices=['direct','adjoint'],default='adjoint')
    p.add_argument('--epochs',type=int,default=180)
    p.add_argument('--agents',type=int,default=3)
    p.add_argument('--train-scenes',type=int,default=48)
    p.add_argument('--test-scenes',type=int,default=12)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--step',type=float,default=.2)
    p.add_argument('--hidden',type=int,default=48)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--train-until',type=float,default=2.4)
    p.add_argument('--eval-until',type=float,default=4.0)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--output',type=Path,default=Path('results/comparison'))
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    scores={}
    for mode in ('none','social'):
        print(f'\n*** Training {mode.upper()} model ***',flush=True)
        cfg=argparse.Namespace(**vars(args))
        cfg.interaction=mode
        cfg.output=args.output/mode
        scores[mode]=run(cfg)
    with (args.output/'comparison.json').open('w',encoding='utf-8') as f:
        json.dump(scores,f,indent=2,ensure_ascii=False)
    with (args.output/'comparison.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['model','gradient','training_seconds','train_mse','future_ade','future_fde','gpu_mb'])
        for mode,m in scores.items():
            w.writerow([mode,m['gradient'],m['train_seconds'],m['final_train_mse'],
                        m['future_ade'],m['future_fde'],m['peak_gpu_mb']])
    fig,axs=plt.subplots(1,2,figsize=(8,4))
    for ax,metric,title in zip(axs,('future_ade','future_fde'),('Future ADE','Future FDE')):
        ax.bar(['No interaction','Social interaction'],[scores['none'][metric],scores['social'][metric]])
        ax.set_title(title); ax.set_ylabel('Synthetic units'); ax.grid(axis='y',alpha=.2)
    fig.tight_layout(); fig.savefig(args.output/'comparison.png',dpi=170);plt.close(fig)
    print('\n--- HELD-OUT COMPARISON (lower is better) ---')
    for mode,score in scores.items():
        print(f'{mode:6s} | ADE {score["future_ade"]:.5f} | FDE {score["future_fde"]:.5f} | '
              f'train {score["train_seconds"]:.2f}s')
    print(f'Results: {args.output.resolve()}')
    print('Important: a single seed/split is preliminary. Repeat with multiple seeds before claims.')


if __name__=='__main__':
    main()
