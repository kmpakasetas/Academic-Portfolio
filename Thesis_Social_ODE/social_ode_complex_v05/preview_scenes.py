"""Visualize true synthetic trajectories before expensive model training."""
import argparse
from pathlib import Path
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from complex_synthetic_data import ALL_MOTIONS, generate_dataset


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--agent-counts',default='3,5,8,12')
    p.add_argument('--density-mode',choices=('fixed-area','fixed-density'),default='fixed-area')
    p.add_argument('--output',type=Path,default=Path('motion_preview.png'))
    a=p.parse_args()
    counts=[int(x) for x in a.agent_counts.split(',')]
    times=torch.linspace(0,4,11)
    fig,axarr=plt.subplots(len(ALL_MOTIONS),len(counts),figsize=(4*len(counts),3.7*len(ALL_MOTIONS)),squeeze=False)
    for i,motion in enumerate(ALL_MOTIONS):
        for j,n in enumerate(counts):
            tr=generate_dataset(motion,1,n,20261211+100000*i+1000*n,times,.2,torch.device('cpu'),a.density_mode)[:,0].numpy()
            ax=axarr[i,j]
            for k in range(n):
                line,=ax.plot(tr[:,k,0],tr[:,k,1],marker='o',markersize=2,linewidth=1.5)
                ax.scatter(tr[0,k,0],tr[0,k,1],marker='s',s=25,color=line.get_color())
                ax.scatter(tr[-1,k,0],tr[-1,k,1],marker='x',s=33,color=line.get_color())
            ax.set(title=f'{motion} | {n} agents',xlabel='x',ylabel='y',aspect='equal')
            ax.grid(alpha=.18)
    fig.suptitle('Synthetic trajectories: squares=start; crosses=end; samples every 0.4s')
    fig.tight_layout()
    fig.savefig(a.output,dpi=130)
    print('Saved',a.output.resolve())

if __name__=='__main__': main()
