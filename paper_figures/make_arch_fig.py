import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":7.5})
fig, ax = plt.subplots(figsize=(7.4, 3.4)); ax.set_xlim(0, 118); ax.set_ylim(0, 46); ax.axis("off")
def box(x,y,w,h,t,fc="#eef3f8",ec="#34506b",bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.25,rounding_size=0.8",fc=fc,ec=ec,lw=0.9))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontweight="bold" if bold else "normal",linespacing=1.25)
def arr(x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=8,lw=0.9,color="#333"))
box(1,18,11,10,"Clip\n16 frames\n224$\\times$224",fc="#f4f4f4",ec="#555")
# two streams
for y,lab,inp,col in ((29,"Appearance stream","frames $x_2..x_{16}$\n224$\\times$224","#dbe9f6"),(6,"Motion stream","differences $x_{t+1}-x_t$\nhalf-res. 112$\\times$112","#fbe4d5")):
    box(16,y,19,9,inp,fc=col); arr(12,23,16,y+4.5)
    box(39,y,13,9,"MobileNetV2\n(BN frozen)",fc=col); arr(35,y+4.5,39,y+4.5)
    box(56,y,14,9,"per-frame\navg+max pool\n$\\to$ Linear (128)",fc=col); arr(52,y+4.5,56,y+4.5)
    box(74,y,15,9,"residual Conv1D\n+ attention\npooling over $t$",fc=col); arr(70,y+4.5,74,y+4.5)
    ax.text(16,y+10.6,lab,fontweight="bold",fontsize=8)
box(95,17.5,21,11,"Gated fusion\n$g=\\sigma(W[a;m])$\n$z=[g\\odot a;\\,(1-g)\\odot m]$",fc="#e8f1e2")
arr(89,33.5,100,28.6); arr(89,10.5,100,17.4)
ax.text(93,32,"$a$",fontsize=8); ax.text(90.5,13,"$m$",fontsize=8)
box(95,3.2,21,9.5,"Head (UHAM)\nMLP 256, dropout 0.3\n$K{=}8$ MC passes",fc="#f6e7e7",ec="#8b3a3a")
arr(105.5,17.5,105.5,12.9)
ax.text(105.5,0.6,"fight prob. $\\bar p$, entropy $H(\\bar p)$",ha="center",fontsize=7)
fig.subplots_adjust(0.01,0.02,0.99,0.99)
for e in ("pdf","png"): fig.savefig(f"figs/fig0_architecture.{e}",dpi=300)
