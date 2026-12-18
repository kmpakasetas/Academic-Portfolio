"""Plot the v0.3/v0.4 network architecture in controlled_models.py.

Place this file beside controlled_models.py and social_model_v03.py.
Run: python plot_network.py
Requires PyTorch and Matplotlib (already used by the experiment).
No training, checkpoints, Graphviz, or changes to the existing model required.
"""
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

VARIANTS = [
    "v03-none-matched", "v03-social", "v04-full", "v04-no-ode-social",
    "v04-no-spatial", "v04-no-temporal", "v04-no-social",
]

def draw_network(model_name, params, width, latent, heads, history, agents,
                 output_shape, social=True, spatial=True, temporal=True):
    """Draw the module-level flow, not an unrolled RK4/autograd graph."""
    fig, ax = plt.subplots(figsize=(12, 12) if model_name.startswith("v04") else (9, 7))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 15 if model_name.startswith("v04") else 9)
    ax.axis("off")
    colors = {"input": "#E2E8F0", "encoder": "#EDE9FE", "vae": "#FEF3C7",
              "ode": "#DBEAFE", "output": "#D1FAE5", "off": "#F1F5F9"}
    nodes = {}

    def box(key, x, y, w, h, title, detail="", color="input"):
        patch = FancyBboxPatch((x-w/2, y-h/2), w, h,
                              boxstyle="round,pad=0.075,rounding_size=0.14",
                              facecolor=colors[color], edgecolor="#475569",
                              linewidth=1.1, zorder=2)
        ax.add_patch(patch)
        ax.text(x, y+0.12 if detail else y, title, ha="center", va="center",
                fontsize=11, fontweight="bold", color="#172554", zorder=3)
        if detail:
            ax.text(x, y-0.18, detail, ha="center", va="center",
                    fontsize=9, color="#334155", zorder=3)
        nodes[key] = (x,y,w,h)

    def arrow(src, dst, start="bottom", end="top", rad=0):
        def port(k, side):
            x,y,w,h=nodes[k]
            return {"top":(x,y+h/2), "bottom":(x,y-h/2),
                    "left":(x-w/2,y), "right":(x+w/2,y)}[side]
        ax.add_patch(FancyArrowPatch(port(src,start),port(dst,end),
                    arrowstyle="-|>", mutation_scale=13, linewidth=1.25,
                    color="#64748B", connectionstyle=f"arc3,rad={rad}", zorder=1))

    fig.suptitle(f"{model_name} | Social ODE architecture", fontsize=18,
                 fontweight="bold", y=.98)
    ax.set_title(f"Trainable parameters: {params:,}  •  H={history}  B=1  N={agents}  •  F=5",
                 fontsize=11, color="#475569", pad=10)

    if model_name.startswith("v04"):
        box("history",6,14.4,6.6,.68,"History",f"[H,B,N,2] = [{history},1,{agents},2]")
        box("proj",6,13.3,6.6,.68,"Input projection",f"Linear 2 → {width}; [B,H,N,{width}]","encoder")
        box("spatial",6,12.2,6.6,.68,"Spatial Self-Attention" if spatial else "Spatial Attention bypass",
            f"{heads} heads | sequence N; residual + LayerNorm" if spatial else "disabled", "encoder" if spatial else "off")
        box("temporal",6,11.1,6.6,.68,"Temporal Self-Attention" if temporal else "Temporal Attention bypass",
            f"{heads} heads | sequence H; time embeddings + residual + LayerNorm" if temporal else "disabled","encoder" if temporal else "off")
        box("pool",6,10.0,6.6,.68,"Temporal mean pooling",f"[B,N,{width}]","encoder")
        for a,b in zip(["history","proj","spatial","temporal"],["proj","spatial","temporal","pool"]):
            arrow(a,b)
        box("mu",2.5,8.85,3.0,.72,"Mean (μ)",f"Linear {width} → {latent}","vae")
        box("var",6,8.85,3.0,.72,"Log variance",f"Linear {width} → {latent}; clamp [-6,4]","vae")
        box("a",9.5,8.85,3.0,.72,"Aggressiveness",f"Linear {width} → {latent}; sigmoid + 0.5","encoder")
        for k in ("mu","var","a"):
            arrow("pool",k)
        box("sample",4.25,7.65,5.0,.72,"Variational sampling","train: z = μ + σ ε   |   eval: z = μ","vae")
        arrow("mu","sample");arrow("var","sample")
        box("aug",6,6.5,6.8,.72,"Augmented initial state",f"concat(z, a) → [B,N,{2*latent}]","vae")
        arrow("sample","aug");arrow("a","aug",end="right",rad=0)
        box("field",6,4.9,10.55,1.52,"LatentInteractionField",
            f"Personal MLP {latent}→{width}→{width}→{latent}   |   " +
            (f"Social MLP {2*latent}→{width}→{width}→{latent}" if social else "Social term disabled"),"ode")
        ax.text(6,4.43,"dz/dt = personal + social   |   da/dt = 0" if social else "dz/dt = personal   |   da/dt = 0",
                fontsize=10,ha="center",va="center",color="#334155",zorder=3)
        arrow("aug","field")
        box("solver",6,3.5,7.8,.72,"RK4 ODE Solver",f"forecast states [F+1,B,N,{latent}] after slicing z; step=0.2 s","ode")
        arrow("field","solver")
        box("decoder",6,2.4,7.1,.72,"MLP Decoder",f"{latent} → {width} → {width} → 2; Tanh hidden layers","output")
        arrow("solver","decoder")
        box("anchor",6,1.3,7.1,.72,"Anchor to last observed position","prediction = history[-1] + xy - xy[:1]","output")
        arrow("decoder","anchor")
        box("out",6,.20,7.1,.63,"Predicted coordinates",f"[F+1,B,N,2] = {output_shape}","output")
        arrow("anchor","out")
        # Show the history anchor bypass.
        ax.plot([2.68,.22,.22,2.45],[14.4,14.4,1.3,1.3],color="#94A3B8",ls="--",lw=1,zorder=0)
        ax.text(.38,6.2,"last observed position",rotation=90,color="#64748B",fontsize=9,ha="left")
        ax.set_ylim(-.35,15)
    else:
        box("hist",6,8.3,6,.83,"History",f"[H,B,N,2] = [{history},1,{agents},2]")
        box("last",6,6.9,6,.83,"Last observed position","history[-1] → [B,N,2]")
        box("field",6,5.3,10.4,1.15,"MultiAgentField",
            f"Personal MLP 2→{width}→{width}→2 | " +
            (f"Interaction MLP 4→{width}→{width}→2; aggression from anchor" if social else "No social interactions"),"ode")
        box("solve",6,3.6,6,.83,"RK4 ODE Solver","step=0.2 s, integrate in coordinate space","ode")
        box("out",6,2,6,.83,"Predicted coordinates",str(output_shape),"output")
        for a,b in zip(["hist","last","field","solve"],["last","field","solve","out"]):
            arrow(a,b)
        ax.text(6,.9,"No encoder, latent sampling or decoder",ha="center",fontsize=11,color="#475569")
    fig.subplots_adjust(left=.03,right=.97,top=.92,bottom=.045)
    return fig

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="v04-full", choices=VARIANTS)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--latent", type=int, default=16)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--history", type=int, default=6)
    parser.add_argument("--agents", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-show", action="store_true", help="Save PNG without opening a window")
    args = parser.parse_args()
    import torch
    from controlled_models import make_model, parameter_count
    if args.agents<1 or args.history<1:
        parser.error("--history and --agents must be positive")
    model = make_model(args.model, width=args.width, latent=args.latent,
                       heads=args.heads, history_count=args.history)
    model.eval()
    history = torch.zeros(args.history,1,args.agents,2)
    times = torch.linspace(2.,4.,6)
    with torch.no_grad():
        prediction, _, _ = model(history,times,step=.2,gradient="direct",sample=False)
    print(model)
    count = parameter_count(model)
    print(f"\nTrainable parameters: {count:,}\nOutput shape: {tuple(prediction.shape)}")
    if args.model.startswith("v04"):
        enc = model.encoder
        width, latent = enc.input_projection.out_features, enc.mu.out_features
        heads = enc.spatial_attn.num_heads if enc.spatial else (
            enc.temporal_attn.num_heads if enc.temporal else args.heads)
        social, spatial, temporal = model.field.social,enc.spatial,enc.temporal
    else:
        width=model.field.personal[0].out_features
        latent,heads=0,0
        social,spatial,temporal=model.field.interaction,False,False
    fig=draw_network(args.model,count,width,latent,heads,args.history,args.agents,
                     tuple(prediction.shape),social,spatial,temporal)
    out=args.output or Path(f"network_{args.model}.png")
    out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out,dpi=180,bbox_inches="tight")
    print(f"Architecture saved to {out.resolve()}")
    if not args.no_show:
        plt.show()
    plt.close(fig)

if __name__ == "__main__":
    main()
