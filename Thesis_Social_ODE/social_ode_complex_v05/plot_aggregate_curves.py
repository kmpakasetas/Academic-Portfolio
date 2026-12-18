"""Plot mean training/validation MSE across seeds for a completed validation run.

Example:
  py plot_aggregate_curves.py --results results_validation
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def render(results: Path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharex='col')
    for row, model in enumerate(('v03-social', 'v04-full')):
        series = {}
        for path in sorted((results/model).glob('seed_*/learning_curves.csv')):
            with path.open(newline='', encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            if not rows: continue
            for key in ('train_future_mse', 'val_future_mse'):
                series.setdefault(key, []).append(np.asarray([float(r[key]) for r in rows]))
        if len(series.get('train_future_mse', [])) == 0:
            raise RuntimeError(f'Missing learning_curves.csv for {model} in {results}')
        for col, (lo, hi) in enumerate(((1, None), (100, None))):
            ax = axes[row, col]
            late_upper = 0.0
            for key, label in (('train_future_mse', 'Training future MSE'),('val_future_mse', 'Validation future MSE')):
                matrix = np.array(series[key], dtype=float)
                if not np.all(np.isfinite(matrix)): raise ValueError('Non-finite curves')
                length = matrix.shape[1]
                epochs = np.arange(1, length+1)
                mean = matrix.mean(axis=0)
                std = matrix.std(axis=0, ddof=1) if matrix.shape[0] > 1 else np.zeros_like(mean)
                ax.plot(epochs, mean, label=label, linewidth=1.7)
                ax.fill_between(epochs, np.maximum(0,mean-std), mean+std, alpha=.11)
                late_upper = max(late_upper, float(np.max((mean+std)[epochs >= lo])))
            ax.set_xlim(left=lo, right=hi)
            ax.set(xlabel='Epoch', ylabel='Future MSE',
                   title=f'{model}: '+('all epochs (log scale)' if col==0 else 'late training (linear scale)'))
            if col==0:
                ax.set_yscale('log')
            else:
                ax.set_ylim(0, late_upper * 1.15)
            ax.grid(alpha=.22)
            ax.legend(loc='upper right', fontsize=9)
    fig.suptitle('Fixed dataset 48/12/12 | mean ± 1 SD across three training seeds', fontsize=14)
    fig.tight_layout()
    out = results/'aggregate_learning_curves.png'
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print('Saved', out)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--results',type=Path,default=Path('results_validation'))
    render(p.parse_args().results)
