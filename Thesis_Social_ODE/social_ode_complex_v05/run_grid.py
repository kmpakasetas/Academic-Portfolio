"""Run fixed-split seven-model experiments across motion profiles and agent counts.

Examples (Windows):
py run_grid.py --motions baseline,turning --agent-counts 3,5 --epochs 2 --seeds 42 --train-scenes 8 --val-scenes 4 --test-scenes 4 --output smoke_results
py run_grid.py --motions baseline,turning,accelerating,mixed --agent-counts 3,5,8,12 --epochs 180 --seeds 42,43,44

Existing successful scenarios are SKIPPED only if config and model/seed coverage match.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from complex_synthetic_data import ALL_MOTIONS
from controlled_models import VARIANTS


def csv_tokens(s, cast=str):
    out = [cast(x.strip()) for x in s.split(',') if x.strip()]
    if not out or len(set(out)) != len(out):
        raise ValueError(f'Empty or duplicate entries: {s}')
    return out


def read_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description='Fixed-size 7-model Social ODE grid benchmark')
    p.add_argument('--motions', default=','.join(ALL_MOTIONS))
    p.add_argument('--agent-counts', default='3,5,8,12')
    p.add_argument('--models', default=','.join(VARIANTS))
    p.add_argument('--epochs', type=int, default=180)
    p.add_argument('--seeds', default='42,43,44')
    p.add_argument('--data-seed', type=int, default=20261211)
    p.add_argument('--train-scenes', type=int, default=48)
    p.add_argument('--val-scenes', type=int, default=12)
    p.add_argument('--test-scenes', type=int, default=12)
    p.add_argument('--lr', type=float, default=0.003)
    p.add_argument('--step', type=float, default=0.2)
    p.add_argument('--width', type=int, default=48)
    p.add_argument('--latent', type=int, default=16)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--kl-weight', type=float, default=0.001)
    p.add_argument('--density-mode', choices=('fixed-area','fixed-density'), default='fixed-area')
    p.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--gradient', choices=('direct','adjoint'), default='direct')
    p.add_argument('--output', type=Path, default=Path('results_complex'))
    a = p.parse_args(argv)
    motions = csv_tokens(a.motions)
    counts = csv_tokens(a.agent_counts, int)
    models = csv_tokens(a.models)
    seeds = csv_tokens(a.seeds, int)
    if any(x not in ALL_MOTIONS for x in motions) or any(x not in VARIANTS for x in models):
        p.error('Unknown motion/model')
    if min(counts) < 2 or a.epochs < 1:
        p.error('At least two agents and one epoch required')
    a.output.mkdir(parents=True,exist_ok=True)
    all_rows = []
    all_runs = []
    total = len(motions)*len(counts)
    number = 0
    for motion in motions:
        for n in counts:
            number += 1
            # Datasets are reproducible and independent across conditions.
            # The SAME per-condition seed is used by all 7 architectures and 3 train seeds.
            condition_data_seed = a.data_seed + 100000 * ALL_MOTIONS.index(motion) + 1000 * n
            out = a.output / f'{motion}_n{n}_{a.density_mode}'
            args = [sys.executable, str(Path(__file__).with_name('validation_experiment.py')),
                    '--motion',motion, '--density-mode',a.density_mode,
                    '--agents',str(n),'--models',','.join(models), '--seeds',','.join(map(str,seeds)),
                    '--data-seed',str(condition_data_seed), '--epochs',str(a.epochs),
                    '--train-scenes',str(a.train_scenes),'--val-scenes',str(a.val_scenes),
                    '--test-scenes',str(a.test_scenes),'--lr',str(a.lr),'--step',str(a.step),
                    '--width',str(a.width),'--latent',str(a.latent),'--heads',str(a.heads),
                    '--kl-weight',str(a.kl_weight),'--device',a.device,
                    '--gradient',a.gradient,'--threads',str(a.threads),'--patience','0',
                    '--output',str(out),'--no-show-plots']
            config_path = out/'config.json'
            result_path = out/'run_results.csv'
            skip = False
            if config_path.is_file() and result_path.is_file():
                cfg = json.loads(config_path.read_text(encoding='utf-8'))
                expected = dict(motion=motion,density_mode=a.density_mode,agents=n,
                                data_seed=condition_data_seed,epochs=a.epochs,
                                train_scenes=a.train_scenes,val_scenes=a.val_scenes,
                                test_scenes=a.test_scenes,lr=a.lr,step=a.step,width=a.width,
                                latent=a.latent,heads=a.heads,kl_weight=a.kl_weight,
                                device=a.device,gradient=a.gradient,threads=a.threads,
                                patience=0,models=','.join(models),seeds=','.join(map(str,seeds)))
                keys_bad = [k for k,v in expected.items() if cfg.get(k)!=v]
                records = read_csv(result_path)
                actual = {(r['model'],int(r['seed'])) for r in records}
                desired = {(model,seed) for model in models for seed in seeds}
                if not keys_bad and actual == desired and len(records)==len(desired):
                    skip = True
                else:
                    raise RuntimeError(f'{out} has existing INCOMPATIBLE results. '
                                       'Move/rename that folder first. '
                                       f'Mismatched config keys: {keys_bad}; result keys: {actual ^ desired}')
            if skip:
                print(f'[{number}/{total}] REUSE {motion} N={n}: completed compatible run.',flush=True)
            else:
                if out.exists() and any(out.iterdir()):
                    raise RuntimeError(f'{out} contains incomplete results. Move it before restarting '
                                       '(the script refuses to silently overwrite).')
                print(f'[{number}/{total}] TRAIN {motion} N={n}: {len(models)} models x {len(seeds)} seeds',flush=True)
                subprocess.run(args,check=True)
                records = read_csv(result_path)
            for row in read_csv(out/'summary.csv'):
                all_rows.append(dict(motion=motion, agents=n, density_mode=a.density_mode,
                                     data_seed=condition_data_seed, **row))
            for row in read_csv(result_path):
                all_runs.append(dict(motion=motion, agents=n, density_mode=a.density_mode,
                                     data_seed=condition_data_seed, **row))
            write_csv(a.output/'grid_summary.csv',all_rows)
            write_csv(a.output/'grid_runs.csv',all_runs)
    print(f'\nAll finished. Summary: {(a.output/"grid_summary.csv").resolve()}')
    from plot_grid import plot_grid
    plot_grid(a.output)

if __name__ == '__main__':
    main()
