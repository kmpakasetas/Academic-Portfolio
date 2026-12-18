"""Make ADE/FDE comparison figures from finished run_grid.py CSVs."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot_grid(root: Path):
    path=root/'grid_summary.csv'
    with path.open(newline='',encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    if not rows:
        raise ValueError('grid_summary.csv is empty')
    motions=list(dict.fromkeys(r['motion'] for r in rows))
    models=list(dict.fromkeys(r['model'] for r in rows))
    for motion in motions:
        fig, axes=plt.subplots(1,2,figsize=(15,5.6))
        for metric, ax in [('test_ade','ADE'), ('test_fde','FDE')]:
            axis=axes[0] if metric=='test_ade' else axes[1]
            for m in models:
                subs=sorted((r for r in rows if r['motion']==motion and r['model']==m),key=lambda x:int(x['agents']))
                if subs:
                    axis.errorbar([int(r['agents']) for r in subs],
                                  [float(r[metric+'_mean']) for r in subs],
                                  yerr=[0 if r[metric+'_std'].lower()=='nan' else float(r[metric+'_std']) for r in subs],
                                  marker='o',capsize=3,label=m)
            axis.set(xlabel='Agents per scene',ylabel=f'Test {ax} (lower is better)',title=f'{motion} | {ax}')
            axis.grid(alpha=.22)
        axes[1].legend(fontsize=7,loc='best')
        fig.tight_layout()
        fig.savefig(root/f'comparison_{motion}.png',dpi=150)
        plt.close(fig)
        print(f'Saved {root/f"comparison_{motion}.png"}')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--results',type=Path,default=Path('results_complex'))
    a=ap.parse_args()
    plot_grid(a.results)
