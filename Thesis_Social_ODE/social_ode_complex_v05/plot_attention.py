"""Detailed neuron-level diagrams of Social ODE Spatial and Temporal Attention.

Run: python plot_attention.py
     python plot_attention.py --block spatial --all-neurons --show
     python plot_attention.py --block temporal --all-neurons --show

Default diagrams describe the reviewed controlled_models.HistoryEncoder:
width=48, heads=4, history=6, agents=3. No PyTorch required for the structural
plot. --verify-model requires controlled_models.py and PyTorch.
Neutral dense edges and empty attention matrices are structural, not weights
from a trained checkpoint. Each dense projection is shared across tokens.
"""
from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.collections import LineCollection

BG='#0e141e'; PANEL='#162131'; TEXT='#e6edf7'; MUTED='#a3afbf'
Q='#fbbf24'; K='#a78bfa'; V='#34d399'; OUT='#60a5fa'; OFF='#64748b'
VARIANTS={'v04-full':(True,True),'v04-no-ode-social':(True,True),
          'v04-no-spatial':(False,True),'v04-no-temporal':(True,False),
          'v04-no-social':(False,True)}

class Canvas:
    def __init__(self,height,max_neurons,full):
        self.fig,self.ax=plt.subplots(figsize=(13,height*.63),facecolor=BG)
        self.fig.subplots_adjust(left=.025,right=.975,top=.992,bottom=.01)
        self.ax.set(xlim=(0,16),ylim=(height,0));self.ax.axis('off')
        self.ax.set_facecolor(BG); self.height=height
        self.limit=max_neurons; self.full=full
    def text(self,x,y,s,size=10,color=TEXT,bold=False,ha='center',**kw):
        self.ax.text(x,y,s,ha=ha,va='center',fontsize=size,color=color,
                     fontweight='bold' if bold else 'normal',zorder=4,**kw)
    def rect(self,x,y,w,h,edge=OFF,fill=PANEL,lw=1):
        self.ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.035,rounding_size=.14',
                          facecolor=fill,edgecolor=edge,linewidth=lw,zorder=2))
    def card(self,x,y,w,h,title,detail='',color=OUT):
        self.rect(x,y,w,h,color)
        self.text(x+w/2,y+.32,title,12,color,True)
        if detail:self.text(x+w/2,y+.68,detail,9,MUTED)
    def line(self,pts,col=MUTED,style='-',inside=False):
        self.ax.plot(*zip(*pts),color=col,lw=1.1,ls=style,zorder=3 if inside else 1)
    def arrow(self,a,b,col=MUTED,style='-',inside=False):
        self.ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,
            color=col,linewidth=1.15,linestyle=style,zorder=3 if inside else 1))
    def dense(self,x,y,w,h,n_in,n_out,col,labels):
        counts=[n if self.full else min(n,self.limit) for n in (n_in,n_out)]
        largest=max(counts)
        step=(h-.56)/max(largest-1,1)
        ys=[y+(h-.48)/2+(np.arange(c)-(c-1)/2)*step for c in counts]
        xs=(x+.48,x+w-.48)
        seg=[[(xs[0],a),(xs[1],b)] for a in ys[0] for b in ys[1]]
        self.ax.add_collection(LineCollection(seg,colors='#8c9fb9',linewidths=.36 if len(seg)>300 else .65,
                        alpha=.06 if len(seg)>300 else .25,zorder=3))
        size=42 if largest<=12 else max(4,1100/largest**1.25)
        for xx,yy,n,true_label,c in zip(xs,ys,(n_in,n_out),labels,(MUTED,col)):
            self.ax.scatter(np.full(len(yy),xx),yy,s=size,facecolor=BG,edgecolors=c,
                            linewidths=.9,zorder=4)
            self.text(xx,y+h-.18,str(n),10,c,True)
            self.text(xx,y+h+.10,true_label,8,MUTED)
    def tokens(self,x,y,w,n,width,tag,color):
        # One visual tile is an entire token vector, not one neuron.
        shown=min(n,8)
        centers=np.linspace(x+.42,x+w-.42,shown)
        for i,xx in enumerate(centers):
            lab=f'{tag}{i+1}' if n<=8 or i<shown-1 else f'{tag}{n}'
            self.rect(xx-.29,y,.58,.41,color,BG)
            self.text(xx,y+.20,lab,9,color,True)
        self.text(x+w/2,y+.68,f'{n} tokens × {width} features'+(' (subset shown)' if shown!=n else ''),8.5,MUTED)
    def matrix(self,x,y,size,seq):
        # Empty structural grid, no invented attention probabilities.
        count=min(seq,8)
        cell=size/count
        for r in range(count):
            for c in range(count):
                self.ax.add_patch(Rectangle((x+c*cell,y+r*cell),cell,cell,
                        facecolor='#202e42',edgecolor='#64748b',linewidth=.60,zorder=3))
        if count!=seq:self.text(x+size/2,y+size+.11,f'{seq}×{seq} grid shown schematically',6.6,MUTED)
    def footer(self):
        self.text(8,self.height-.28,
                  ('All projection neurons shown' if self.full else f'Up to {self.limit} neurons per projection layer')+
                  ' • token grids are schematic • no learned attention scores or weights',8.5,MUTED)
        return self.fig

def draw(block,model,width,heads,history,agents,max_neurons,full):
    temporal=block=='temporal'; L=history if temporal else agents
    dh=width//heads
    enabled=VARIANTS[model][int(temporal)]
    name='Temporal Self-Attention' if temporal else 'Spatial Self-Attention'
    shape=f'[B×N,H,{width}]' if temporal else f'[B×H,N,{width}]'
    example=f'[{agents},{history},{width}]' if temporal else f'[{history},{agents},{width}]'
    mode='time steps for one agent' if temporal else 'agents at one time step'
    tag='t' if temporal else 'A'
    if not enabled:
        c=Canvas(5.3,max_neurons,full)
        c.text(8,.48,model+' • '+name,20,bold=True)
        c.card(2,1.3,12,1.2,'Input sequence',f'{L} tokens × {width} features',OFF)
        c.arrow((8,2.5),(8,2.8),OFF)
        c.card(2,2.8,12,1.45,'BYPASSED','Disabled in this variant; no Attention or LayerNorm weights',OFF)
        return c.footer()
    # Row count is configurable, two heads per row for readable panels.
    rows=(heads+1)//2
    head_top=9.40; head_h=4.72; pitch=5.04
    head_bottom=head_top+rows*pitch-.32
    concat_y=head_bottom+.62
    out_y=concat_y+1.55
    residual_y=out_y+4.0
    norm_y=residual_y+1.46
    final_y=norm_y+1.46
    height=final_y+1.85
    c=Canvas(height,max_neurons,full)
    c.text(8,.49,model+' • '+name,20,bold=True)
    params=4*width*width+6*width+(history*width if temporal else 0)
    c.text(8,1.02,f'{heads} heads • d_head={dh} • sequence length={L} • {params:,} parameters incl. norm'+(' and time embeddings' if temporal else ''),10.5,MUTED)

    # Input and residual source after position embedding.
    c.card(.65,1.42,14.7,1.95,'Reshaped input sequence',f'{shape} = {example} for B=1  |  tokens = {mode}',K)
    c.tokens(3.0,2.37,10,L,width,tag,K)
    pre_end=3.37
    if temporal:
        c.arrow((8,pre_end),(8,pre_end+.23))
        c.card(2.4,pre_end+.23,11.2,.95,'Add learned temporal position embeddings',f'[1,{history},{width}] distributed across the B×N sequences',K)
        pre_end+=1.18
    # In spatial plot leave an explicit stage for identity, keeping geometry common.
    else:
        c.arrow((8,pre_end),(8,pre_end+.23))
        c.card(2.4,pre_end+.23,11.2,.95,'No temporal position embeddings','Only current-frame agents enter this sequence',K)
        pre_end+=1.18
    # Residual bypass travels along outer left edge from the same x used for QKV.
    c.line([(2.4,pre_end-.48),(.27,pre_end-.48),(.27,residual_y+.6),(2.05,residual_y+.6)],OUT,'--')
    c.arrow((2.05,residual_y+.6),(2.4,residual_y+.6),OUT,'--')
    c.text(.14,(pre_end+residual_y)/2,'residual: original input x',7.4,MUTED,rotation=90)

    # Three projections of the same input token, repeated across all L.
    centers=[2.92,8,13.08]
    c.line([(8,pre_end),(8,4.76),(2.92,4.76)])
    c.line([(8,4.76),(13.08,4.76)])
    for xc,(lab,col) in zip(centers,[('Query (Q)',Q),('Key (K)',K),('Value (V)',V)]):
        c.arrow((xc,4.76),(xc,4.98))
        x=xc-2.37
        c.card(x,4.98,4.74,2.95,lab,f'Linear {width} → {width}  |  {width*(width+1):,} params',col)
        c.dense(x+.30,5.91,4.14,1.68,width,width,col,('input',lab.split()[0].lower()))
    for xc in centers:c.line([(xc,7.93),(xc,8.15)])
    c.line([(2.92,8.15),(13.08,8.15)])
    c.arrow((8,8.15),(8,8.36))
    c.card(2.4,8.36,11.2,.51,'Reshape and split Q, K, V into heads',color=K)
    c.text(8,9.12,f'each head receives Qₕ, Kₕ, Vₕ ∈ R^({L}×{dh})',8.5,MUTED)

    # Independent attention heads; one panel per head. Each displays full token pair grid.
    head_out=[]
    for i in range(heads):
        row,col=divmod(i,2); x=.65+col*7.55; y=head_top+row*pitch
        w=7.15
        c.card(x,y,w,head_h,f'Attention head {i+1}',f'Qₕ, Kₕ, Vₕ: [{L},{dh}] each',K)
        # three input matrices, not three hidden layers
        for j,(label,co) in enumerate([('Qₕ',Q),('Kₕ',K),('Vₕ',V)]):
            xx=x+.85+j*2.7
            c.rect(xx-.52,y+.99,1.04,.47,co,BG)
            c.text(xx,y+1.18,label,10,co,True)
            c.text(xx,y+1.39,f'{L}×{dh}',7.3,MUTED)
        c.line([(x+.85,y+1.46),(x+.85,y+1.68),(x+1.85,y+1.68)],Q,inside=True)
        c.line([(x+3.55,y+1.46),(x+3.55,y+1.68),(x+1.85,y+1.68)],K,inside=True)
        c.arrow((x+1.85,y+1.68),(x+1.85,y+1.92),K,inside=True)
        c.text(x+1.85,y+2.10,'QKᵀ / √d_head',9.4,TEXT,True)
        c.text(x+1.85,y+2.43,f'scores: {L} × {L}',8.5,MUTED)
        c.text(x+3.45,y+2.43,'row softmax →',8,OUT)
        grid_x=x+4.53; grid_y=y+1.89; gridsize=1.15
        c.matrix(grid_x,grid_y,gridsize,L)
        c.text(grid_x+gridsize/2,y+1.71,'keys',7.5,MUTED)
        c.text(grid_x-.15,grid_y+gridsize/2,'queries',7.3,MUTED,rotation=90)
        c.text(grid_x+gridsize/2,y+3.22,f'Aₕ [{L},{L}]',8.5,OUT,True)
        c.line([(x+6.25,y+1.46),(x+6.25,y+3.45),(x+5.7,y+3.45)],V,inside=True)
        c.arrow((x+5.7,y+3.45),(x+5.3,y+3.45),V,inside=True)
        c.text(x+3.55,y+3.49,'Aₕ Vₕ  =  context',10.2,TEXT,True)
        c.line([(grid_x-.06,y+3.04),(grid_x-.28,y+3.04),(grid_x-.28,y+3.29)],OUT,inside=True)
        c.arrow((grid_x-.28,y+3.29),(grid_x-.28,y+3.36),OUT,inside=True)
        c.rect(x+1.50,y+3.78,4.15,.58,OUT,BG)
        c.text(x+3.57,y+4.05,f'Oₕ ∈ R^({L}×{dh})',10,OUT,True)
        head_out.append((x+w/2,y+head_h))

    # Not sequential heads: explicit gather caption and output combined.
    c.text(8,head_bottom+.25,'Heads run in parallel on separate feature slices of the same sequence',9,MUTED)
    c.arrow((8,head_bottom+.39),(8,concat_y),OUT)
    c.card(2.4,concat_y,11.2,1.24,'Concatenation of head outputs',f'[{L},{dh}] × {heads} → [{L},{width}]  |  concatenate features, not tokens',OUT)
    c.arrow((8,concat_y+1.24),(8,out_y),OUT)
    c.card(2.4,out_y,11.2,3.69,'Output projection',f'Linear Wᴼ: {width} → {width}  |  {width*(width+1):,} parameters; shared by all tokens',OUT)
    c.dense(3.3,out_y+1.0,9.4,2.33,width,width,OUT,('concat','projected'))
    c.arrow((8,out_y+3.69),(8,residual_y),OUT)
    c.card(2.4,residual_y,11.2,1.14,'Residual connection','x + Attention(x)  |  element-wise addition',OUT)
    c.arrow((8,residual_y+1.14),(8,norm_y),OUT)
    c.card(2.4,norm_y,11.2,1.14,'Layer Normalization',f'normalize {width} features per token → γ ⊙ normalized(x) + β  |  {2*width} params',OUT)
    c.arrow((8,norm_y+1.14),(8,final_y),OUT)
    c.card(2.4,final_y,11.2,1.15,'Output sequence',f'{shape}  |  '+('next: temporal mean pooling' if temporal else 'next: reshape and temporal attention'),OUT)
    return c.footer()

def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model',choices=VARIANTS,default='v04-full')
    parser.add_argument('--block',choices=['both','spatial','temporal'],default='both')
    parser.add_argument('--width',type=int,default=48)
    parser.add_argument('--heads',type=int,default=4)
    parser.add_argument('--history',type=int,default=6)
    parser.add_argument('--agents',type=int,default=3)
    parser.add_argument('--max-neurons',type=int,default=10)
    parser.add_argument('--all-neurons',action='store_true')
    parser.add_argument('--verify-model',action='store_true')
    parser.add_argument('--show',action='store_true')
    parser.add_argument('--output-dir',type=Path,default=Path('attention_plots'))
    a=parser.parse_args()
    if min(a.width,a.heads,a.history,a.agents,a.max_neurons)<1 or a.width%a.heads:
        parser.error('positive dimensions required; width divisible by heads')
    if a.max_neurons<2:parser.error('--max-neurons requires at least 2')
    blocks=['spatial','temporal'] if a.block=='both' else [a.block]
    if a.verify_model:
        from controlled_models import make_model
        enc=make_model(a.model,width=a.width,heads=a.heads,history_count=a.history).encoder
        for block in blocks:
            is_enabled=getattr(enc,block)
            if is_enabled!=VARIANTS[a.model][int(block=='temporal')]:
                raise RuntimeError(f'{block}: enabled flag differs from model')
            if is_enabled:
                layer=getattr(enc,block+'_attn'); norm=getattr(enc,block+'_norm')
                assert layer.embed_dim==a.width and layer.num_heads==a.heads
                assert tuple(layer.in_proj_weight.shape)==(3*a.width,a.width)
                assert tuple(layer.out_proj.weight.shape)==(a.width,a.width)
                expected=4*a.width*a.width+6*a.width
                actual=sum(p.numel() for p in layer.parameters())+sum(p.numel() for p in norm.parameters())
                assert expected==actual
                if block=='temporal':assert tuple(enc.time_embeddings.shape)==(1,a.history,a.width)
                print(f'Verified {block}: {actual:,} attention + norm parameters')
    a.output_dir.mkdir(parents=True,exist_ok=True)
    for block in blocks:
        fig=draw(block,a.model,a.width,a.heads,a.history,a.agents,a.max_neurons,a.all_neurons)
        path=a.output_dir/f'{a.model}_{block}_attention.png'
        fig.savefig(path,dpi=155,facecolor=BG,bbox_inches='tight',pad_inches=.12)
        print(f'Saved {path.resolve()}')
        if not a.show:plt.close(fig)
    if a.show:plt.show()
if __name__=='__main__':main()
