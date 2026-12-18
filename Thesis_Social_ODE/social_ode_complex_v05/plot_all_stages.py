"""Social ODE — complete stage-by-stage architecture diagrams.

Default: python plot_all_stages.py
    creates one dark PNG per variant in network_plots/.
Single model: python plot_all_stages.py --model v04-full --show
For the exact defaults of the reviewed controlled_models.py. Dimensions are
configurable. Optional --verify-model instantiates controlled_models.make_model
and checks its parameter count (requires PyTorch). No training/checkpoint needed.
Circles/edges represent structure, not learned weights or attention scores.
"""
from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.collections import LineCollection

VARIANTS = {
    'v03-none-matched': (False, False, False, False),
    'v03-social': (False, False, False, True),
    'v04-full': (True, True, True, True),
    'v04-no-ode-social': (True, True, True, False),
    'v04-no-spatial': (True, False, True, True),
    'v04-no-temporal': (True, True, False, True),
    'v04-no-social': (True, False, True, False),
}
BG='#0e141e'; PANEL='#162131'; TEXT='#e6edf7'; MUTED='#a3afbf'
ENC='#a78bfa'; VAE='#fbbf24'; ODE='#60a5fa'; OUT='#34d399'; OFF='#64748b'

def nparams(dims):
    return sum((a+1)*b for a,b in zip(dims[:-1],dims[1:]))

def parameter_count(name,w,l,h):
    v4,sp,te,so=VARIANTS[name]
    if not v4:
        w=48 if so else 71
        return nparams([2,w,w,2])+(nparams([4,w,w,2])+nparams([2,w//2,2]) if so else 0)
    attn=4*w*w+6*w # Q,K,V + output projection + biases + LayerNorm
    return nparams([2,w])+3*nparams([w,l])+int(sp)*attn+int(te)*(attn+h*w)+nparams([l,w,w,l])+int(so)*nparams([2*l,w,w,l])+nparams([l,w,w,2])

class Diagram:
    def __init__(self,name,height,width,latent,heads,history,agents,max_neurons,full):
        self.fig,self.ax=plt.subplots(figsize=(13,height*.64),facecolor=BG)
        self.fig.subplots_adjust(left=.025,right=.975,top=.992,bottom=.01)
        self.ax.set(xlim=(0,16),ylim=(height,0));self.ax.axis('off');self.ax.set_facecolor(BG)
        self.max_neurons=max_neurons;self.full=full
        self.text(8,.42,name,23,bold=True)
        self.text(8,.98,f'{parameter_count(name,width,latent,history):,} registered trainable parameters  |  H={history}  B=1  N={agents}  F=5',11,color=MUTED)
        self.height=height
    def text(self,x,y,s,size=10,color=TEXT,bold=False,ha='center',**kw):
        self.ax.text(x,y,s,ha=ha,va='center',fontsize=size,color=color,fontweight='bold' if bold else 'normal',zorder=4,**kw)
    def rect(self,x,y,w,h,edge=OFF,fill=PANEL,alpha=1,lw=1):
        self.ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.035,rounding_size=0.14',facecolor=fill,edgecolor=edge,alpha=alpha,linewidth=lw,zorder=2))
    def card(self,x,y,w,h,title,subtitle='',color=ODE,off=False):
        self.rect(x,y,w,h,OFF if off else color,fill='#151d29' if off else PANEL)
        self.text(x+w/2,y+.33,title,12,OFF if off else color,True)
        if subtitle:self.text(x+w/2,y+.73,subtitle,9,MUTED)
    def arrow(self,a,b,color=MUTED,style='-',rad=0,inside=False):
        self.ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,color=color,linewidth=1.2,linestyle=style,connectionstyle=f'arc3,rad={rad}',zorder=3 if inside else 1))
    def line(self,pts,color=MUTED,style='-'):
        self.ax.plot(*zip(*pts),color=color,lw=1.1,ls=style,zorder=1)
    def neurons(self,x,y,w,h,dims,activations=None,off=False):
        """Draw evenly selected real neurons; labels show actual counts."""
        activations=activations or ['Input']+['Tanh']*(len(dims)-2)+['Output']
        biggest=max(dims)
        counts=[n if self.full else min(n,max(2,int(np.ceil(n*min(1,self.max_neurons/biggest))))) for n in dims]
        step=(h-.65)/max(max(counts)-1,1)
        xs=np.linspace(x+.40,x+w-.40,len(dims))
        ys=[y+(h-.42)/2+(np.arange(k)-(k-1)/2)*step for k in counts]
        for i in range(len(xs)-1):
            seg=[[(xs[i],a),(xs[i+1],b)] for a in ys[i] for b in ys[i+1]]
            self.ax.add_collection(LineCollection(seg,colors='#7d91aa',linewidths=.35 if len(seg)>300 else .65,alpha=.065 if len(seg)>300 else .22,zorder=3))
        size=42 if max(counts)<=12 else max(4,1100/max(counts)**1.25)
        for i,(xx,yy,n,shown,act) in enumerate(zip(xs,ys,dims,counts,activations)):
            c=OFF if off else VAE if i==0 else OUT if i==len(dims)-1 else ODE
            self.ax.scatter(np.full(shown,xx),yy,s=size,facecolor=BG,edgecolors=c,linewidths=.95,zorder=4)
            self.text(xx,y+h-.23,str(n),10,c,True)
            self.text(xx,y+h+.04,act,8,MUTED)
    def mlp(self,x,y,w,h,title,dims,acts=None,color=ODE,off=False,note=''):
        self.card(x,y,w,h,title,f'{" → ".join(map(str,dims))}  |  {nparams(dims):,} parameters',color,off)
        self.neurons(x+.3,y+.97,w-.6,h-1.42,dims,acts,off)
        if note:self.text(x+w/2,y+h-.16,note,7.8,MUTED)
    def simple(self,x,y,w,h,title,detail,color=ODE,off=False):
        self.card(x,y,w,h,title,detail,color,off)
    def attention(self,x,y,w,h,name,seq,width,heads,enabled,temporal):
        detail=f'{seq} tokens per sequence • {heads} heads • d_head={width//heads}' if enabled else 'Bypassed — no attention, no parameters'
        self.card(x,y,w,h,name,detail,ENC,not enabled)
        if not enabled:
            self.text(x+w/2,y+h*.54,'IDENTITY / BYPASS',14,OFF,True)
            self.text(x+w/2,y+h*.72,'Input sequence retained unchanged',10,MUTED)
            return
        if temporal:self.text(x+w/2,y+1.06,'+ learned time embeddings',8,MUTED)
        for i,t in enumerate(('Q','K','V')):
            xx=x+.75+i*(w-1.5)/2
            self.rect(xx-.52,y+1.37,1.04,.55,ENC,fill=BG)
            self.text(xx,y+1.56,t,10,ENC,True)
            self.text(xx,y+1.78,f'{width}→{width}',7,MUTED)
        self.text(x+w/2,y+2.18,'split → scaled dot-product attention + softmax',8.4,TEXT)
        for i in range(heads):
            xx=x+.55+(i+.5)*(w-1.1)/heads
            self.ax.scatter([xx],[y+2.63],s=90,c=ENC,alpha=.7,zorder=4)
            if heads<=8:self.text(xx,y+2.63,str(i+1),7,BG,True)
        self.text(x+w/2,y+3.03,f'Concatenate {heads} heads → output projection {width}→{width}',8.5,MUTED)
        self.text(x+w/2,y+3.36,'Residual + LayerNorm',9,TEXT,True)
    def footer(self):
        self.text(8,self.height-.29,('All neurons' if self.full else f'Up to {self.max_neurons} representative neurons per layer')+' • dimensions are exact • gray = disabled or inactive • neutral edges = connectivity only',8.5,MUTED)
        return self.fig

def draw_v04(name,w,l,heads,h,n,limit,full):
    _,sp,te,so=VARIANTS[name]
    d=Diagram(name,35,w,l,heads,h,n,limit,full)
    # Encoder start
    d.simple(.55,1.6,5.3,1.25,'History','[H,B,N,2] = [%d,1,%d,2]'%(h,n),ENC)
    d.arrow((5.85,2.2),(6.35,2.2))
    d.mlp(6.35,1.42,9.1,3.2,'Input projection',[2,w],['x,y','features'],ENC)
    d.line([(10.9,4.62),(10.9,4.83),(4.1,4.83)])
    d.arrow((4.1,4.83),(4.1,5.05))
    d.attention(.55,5.05,7.15,3.72,'Spatial Self-Attention',n,w,heads,sp,False)
    d.arrow((7.7,6.91),(8.3,6.91))
    d.attention(8.3,5.05,7.15,3.72,'Temporal Self-Attention',h,w,heads,te,True)
    d.line([(11.88,8.77),(11.88,9.02),(8,9.02)])
    d.arrow((8,9.02),(8,9.23))
    d.simple(3.2,9.23,9.6,1.16,'Temporal mean pooling',f'mean across H frames → [B,N,{w}]',ENC)
    # Posterior, alongside aggression
    centers=[2.92,8,13.08]
    d.line([(8,10.39),(8,10.64),(2.92,10.64)])
    d.line([(8,10.64),(13.08,10.64)])
    for c in centers:d.arrow((c,10.64),(c,10.95))
    d.mlp(.55,10.95,4.74,3.45,'Mean projection',[w,l],['features','μ'],VAE)
    d.mlp(5.63,10.95,4.74,3.45,'Log variance projection',[w,l],['features','logvar'],VAE,note='clamp [-6,4]')
    d.mlp(10.71,10.95,4.74,3.45,'Aggressiveness',[w,l],['features','Sigmoid + .5'],ENC,not so,note='computed but inactive' if not so else 'a is fixed during ODE integration')
    d.line([(2.92,14.4),(2.92,14.64),(4.64,14.64)])
    d.line([(8,14.4),(8,14.64),(4.64,14.64)])
    d.arrow((4.64,14.64),(4.64,14.91))
    d.simple(.55,14.91,8.18,1.35,'Reparameterization / sampling','train: z = μ + exp(.5 logvar) ε    |    eval: z = μ',VAE)
    d.simple(9.26,14.91,6.19,1.35,'KL regularization','posterior vs N(0,I) → training loss',VAE)
    d.line([(8,14.64),(12.36,14.64)])
    d.arrow((12.36,14.64),(12.36,14.91),style='--')
    # a routed independently down the outer edge (not through sampling or KL)
    d.line([(15.45,12.67),(15.75,12.67),(15.75,16.58),(12.55,16.58)],OFF if not so else ENC)
    d.arrow((12.55,16.58),(12.55,16.85),OFF if not so else ENC)
    d.line([(4.64,16.26),(4.64,16.53),(8,16.53)])
    d.arrow((8,16.53),(8,16.85))
    d.simple(3.45,16.85,10.0,1.14,'Augmented latent initial state',f'concat(z, a) → [B,N,{2*l}]  |  a carried unchanged',VAE)
    # Dynamics
    d.line([(8,17.99),(8,18.24),(4.1,18.24)])
    d.line([(8,18.24),(11.9,18.24)],OFF if not so else MUTED)
    d.arrow((4.1,18.24),(4.1,18.48));d.arrow((11.9,18.24),(11.9,18.48),OFF if not so else MUTED)
    d.mlp(.55,18.48,7.15,4.02,'Personal dynamics MLP',[l,w,w,l],['z_i','Tanh','Tanh','personal'],ODE)
    if so:
        d.mlp(8.3,18.48,7.15,4.02,'Interaction intensity MLP',[2*l,w,w,l],['z_i, z_j','Tanh','Tanh','k(i,j)'],ODE,note='0.15 × tanh(output)')
    else:
        d.card(8.3,18.48,7.15,4.02,'Social dynamics','Disabled — no intensity MLP',ODE,True)
        d.text(11.87,20.36,'Social contribution = 0',14,OFF,True)
        d.text(11.87,21.02,'No agent-to-agent term in ODE',10,MUTED)
    d.line([(4.1,22.5),(4.1,22.76),(8,22.76)])
    if so:d.line([(11.9,22.5),(11.9,22.76),(8,22.76)])
    d.arrow((8,22.76),(8,23.02))
    d.card(.55,23.02,14.9,1.55,'LatentInteractionField: derivative',
           'dz_i/dt = personal_i + mean_j [ a_i ⊙ k(i,j) / (||z_i − z_j|| + 0.30) ]' if so else 'dz_i/dt = personal_i     |     social = 0',ODE)
    d.text(8,24.20,'da/dt = 0     |     no self-interaction' if so else 'da/dt = 0     |     a cannot affect the forecast',9,MUTED)
    d.arrow((8,24.57),(8,24.86))
    d.card(.55,24.86,14.9,2.15,'RK4 ODE Solver','Repeated field evaluation • 0.2 s internal steps • cutoff + 5 future states',ODE)
    xx=np.linspace(2.0,14.0,6)
    for i,x in enumerate(xx):
        d.rect(x-.35,25.9,.7,.52,ODE,BG)
        d.text(x,26.16,f'z{i}',10,ODE,True)
        d.text(x,26.65,f'{2+.4*i:.1f} s',8,MUTED)
        if i<5:d.arrow((x+.38,26.16),(xx[i+1]-.38,26.16),ODE,inside=True)
    d.arrow((8,27.01),(8,27.29))
    d.mlp(3.2,27.29,9.6,3.92,'Trajectory decoder MLP',[l,w,w,2],['z(t)','Tanh','Tanh','x,y'],OUT)
    d.arrow((8,31.21),(8,31.49))
    d.simple(2.4,31.49,11.2,1.14,'Anchor to observed position','prediction = history[-1] + xy − xy[:1]',OUT)
    d.line([(.55,2.2),(.23,2.2),(.23,32.06),(2.1,32.06)],OUT,'--')
    d.arrow((2.1,32.06),(2.4,32.06),OUT,'--')
    d.text(.13,29.3,'last observed position',7.4,MUTED,rotation=90)
    d.arrow((8,32.63),(8,32.92))
    d.simple(2.4,32.92,11.2,1.18,'Predicted coordinates',f'[F+1,B,N,2] = [6,1,{n},2] • 5 future positions per agent',OUT)
    return d.footer()

def draw_v03(name,w,l,heads,h,n,limit,full):
    _,_,_,so=VARIANTS[name];w=48 if so else 71
    d=Diagram(name,19.1,w,l,heads,h,n,limit,full)
    d.simple(2.6,1.4,10.8,1.2,'History',f'[H,B,N,2] = [{h},1,{n},2]',ENC)
    d.arrow((8,2.6),(8,2.87))
    d.simple(2.6,2.87,10.8,1.2,'Last observed positions','history[-1] → [B,N,2] • earlier history not used',ENC)
    d.line([(8,4.07),(8,4.36),(4.1,4.36)])
    d.arrow((4.1,4.36),(4.1,4.65))
    d.mlp(.55,4.65,7.15,4.0,'Personal dynamics MLP',[2,w,w,2],['x,y','Tanh','Tanh','velocity'],ODE)
    if so:
        d.line([(8,4.36),(11.9,4.36)])
        d.arrow((11.9,4.36),(11.9,4.65))
        d.mlp(8.3,4.65,7.15,4.0,'Interaction intensity MLP',[4,w,w,2],['x_i, x_j','Tanh','Tanh','k(i,j)'],ODE,note='0.6 × tanh(output)')
        d.mlp(8.3,9.0,7.15,3.6,'Aggressiveness MLP',[2,w//2,2],['anchor','Tanh','Sigmoid + .5'],ENC)
        d.line([(15.45,6.65),(15.72,6.65),(15.72,12.8),(10.5,12.8)])
        d.line([(11.88,12.6),(11.88,12.8),(10.5,12.8)])
        d.arrow((10.5,12.8),(10.5,13.03))
    else:
        d.card(8.3,4.65,7.15,4.0,'Social dynamics','Disabled — no social MLPs instantiated',ODE,True)
        d.text(11.88,6.7,'Personal dynamics only',13,OFF,True)
        d.simple(8.3,9.0,7.15,3.6,'Aggressiveness','Not instantiated',ENC,True)
    d.line([(4.1,8.65),(4.1,12.8),(5.5,12.8)])
    d.arrow((5.5,12.8),(5.5,13.03))
    if so:
        d.line([(13.4,3.47),(15.92,3.47),(15.92,8.86),(11.88,8.86)],ENC,'--')
        d.arrow((11.88,8.86),(11.88,9.0),ENC,'--')
    d.card(.55,13.03,14.9,1.56,'MultiAgentField: coordinate-space derivative',
           'dx_i/dt = personal_i + mean_j [a_i ⊙ k(i,j) / (||x_i − x_j|| + 0.15)]' if so else 'dx_i/dt = personal_i',ODE)
    d.text(8,14.21,'No VAE, latent space or decoder • direct position-space dynamics',9,MUTED)
    d.arrow((8,14.59),(8,14.87))
    d.card(.55,14.87,14.9,1.85,'RK4 ODE Solver','Repeated field evaluation • 0.2 s steps • 6 output states',ODE)
    xx=np.linspace(2,14,6)
    for i,x in enumerate(xx):
        d.rect(x-.35,15.9,.7,.50,ODE,BG);d.text(x,16.15,f'x{i}',10,ODE,True)
        if i<5:d.arrow((x+.38,16.15),(xx[i+1]-.38,16.15),ODE,inside=True)
    d.arrow((8,16.72),(8,16.96))
    d.simple(2.4,16.96,11.2,.95,'Predicted coordinates',f'[6,1,{n},2] • 5 future positions per agent',OUT)
    return d.footer()

def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model',choices=['all',*VARIANTS],default='all')
    parser.add_argument('--width',type=int,default=48)
    parser.add_argument('--latent',type=int,default=16)
    parser.add_argument('--heads',type=int,default=4)
    parser.add_argument('--history',type=int,default=6)
    parser.add_argument('--agents',type=int,default=3)
    parser.add_argument('--max-neurons',type=int,default=10)
    parser.add_argument('--all-neurons',action='store_true')
    parser.add_argument('--verify-model',action='store_true')
    parser.add_argument('--show',action='store_true')
    parser.add_argument('--output-dir',type=Path,default=Path('network_plots'))
    args=parser.parse_args()
    if min(args.width,args.latent,args.heads,args.history,args.agents,args.max_neurons)<1 or args.width%args.heads:
        parser.error('positive dimensions required, width divisible by heads')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    names=list(VARIANTS) if args.model=='all' else [args.model]
    for name in names:
        if args.verify_model:
            from controlled_models import make_model,parameter_count as actual_count
            m=make_model(name,width=args.width,latent=args.latent,heads=args.heads,history_count=args.history)
            expected=parameter_count(name,args.width,args.latent,args.history)
            actual=actual_count(m)
            if expected!=actual:raise RuntimeError(f'{name}: diagram count {expected} != model count {actual}; source may differ')
        fn=draw_v04 if VARIANTS[name][0] else draw_v03
        fig=fn(name,args.width,args.latent,args.heads,args.history,args.agents,args.max_neurons,args.all_neurons)
        path=args.output_dir/f'{name}_all_stages.png'
        fig.savefig(path,dpi=155,facecolor=BG,bbox_inches='tight',pad_inches=.12)
        print(f'Saved {path}  |  parameters={parameter_count(name,args.width,args.latent,args.history):,}')
        if not args.show:plt.close(fig)
    if args.show:plt.show()
if __name__=='__main__':main()
