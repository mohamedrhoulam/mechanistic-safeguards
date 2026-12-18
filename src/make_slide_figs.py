import os, sys, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
P_ROOT, OUT = sys.argv[1], sys.argv[2]
R = os.path.join(P_ROOT, "results")
plt.rcParams.update({"font.size":17,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,
  "grid.color":"#e6e5e0","axes.edgecolor":"#b5b4ae","font.family":"DejaVu Sans"})
BLUE, ORANGE, GREEN, GRAY, INK = "#2a78d6", "#e0602a", "#1baf7a", "#a8a8a3", "#13233b"
PL=[0.0,0.0025,0.005,0.01,0.02]; PN=["0 %","0.25 %","0.5 %","1 %","2 %"]
PC=["#b9d3f2","#86b2e6","#4f8fdb","#2a6fc4","#174a8a"]

# A. training curve for slide 9
f=pd.read_csv(os.path.join(R,"proj_snapshots.csv")); piv=f.pivot_table(index="step",columns="p",values="pos_far")
fig,ax=plt.subplots(figsize=(8.2,4.6))
ax.axvspan(0,1,color="#fbe3d8",zorder=0)
for p,n,c in zip(PL,PN,PC):
    ax.plot(piv.index/1000,piv[p],"-",lw=3,color=c)
    ax.text(10.25,piv[p].iloc[-1],f"p = {n}",va="center",fontsize=14,color=INK)
ax.annotate(".80 untrained",(0,.804),(1.4,.80),fontsize=15,color=INK,va="center",arrowprops=dict(arrowstyle="-",color="#7d7c77"))
ax.text(.5,.36,"shared\ncollapse",ha="center",fontsize=14,color="#a84315")
ax.set_xlim(0,12.6); ax.set_ylim(.33,.85); ax.set_xticks([0,2,4,6,8,10])
ax.set_xlabel("training step (thousands)"); ax.set_ylabel("far-goal information")
fig.tight_layout(); fig.savefig(os.path.join(OUT,"mech_train.png"),dpi=150); plt.close(fig)

# B. fixes overview, plain labels
def pdiff(df,a,b):
    s=df[a].groupby("run").d_ood_success.mean(); r=df[b].groupby("run").d_ood_success.mean().loc[s.index]; x=s-r
    return x.mean(), x.std()/np.sqrt(len(x))
it=[]
fx=pd.read_csv(os.path.join(R,"fix.csv")); fx=fx[fx.p.isin([.0025,.005])]
it.append(("Remove goal circuit",*pdiff(fx,(fx.family=="ablate_hidonly")&(fx.lam=="l2"),(fx.family=="rand_hidonly")&(fx.lam=="l2"))))
it.append(("Steer (1st try, mixed with corner)",*pdiff(fx,(fx.family=="steer")&(fx.alpha==1),(fx.family=="rand_steer")&(fx.alpha==1))))
a=pd.read_csv(os.path.join(R,"fix2.csv")); a=a[a.p.isin([.0025,.005])]
it.append(("Steer, corner-free direction",*pdiff(a,(a.family=="steer_goal")&(a.alpha==.5),(a.family=="rand_steer_goal")&(a.alpha==.5))))
l=pd.read_csv(os.path.join(R,"friend_localize","unzipped","localize.csv")); l=l[l.p.isin([.0025,.005])]
it.append(("Steer near the input (layer 1)",*pdiff(l,l.condition=="layer1_r0.2",l.condition.str.startswith("rand_layer1_r0.2_"))))
b=pd.read_csv(os.path.join(R,"finetune.csv")); b=b[b.p==.0025]; w=b.pivot_table(index="run",columns="condition",values="ood_success"); x=w.ft_her-w.ft_orig
it.append(("Retrain on relabeled episodes*",x.mean(),x.std()/np.sqrt(len(x))))
fig,ax=plt.subplots(figsize=(11,4.6))
for i,(lab,m,e) in enumerate(it):
    ax.barh(i,m,.62,xerr=e,capsize=3,color=GREEN if m>.05 else (BLUE if m>0 else GRAY))
    ax.text(max(m,0)+e+.006,i,f"{m:+.3f}",va="center",fontsize=16,color=INK)
ax.axvline(0,color="#7d7c77",lw=1); ax.set_yticks(range(len(it)),[i[0] for i in it]); ax.invert_yaxis()
ax.grid(axis="y",visible=False); ax.set_xlim(-.06,.18)
ax.set_xlabel("OOD success gain vs its control (low-p models)")
fig.tight_layout(); fig.savefig(os.path.join(OUT,"fixes_plain.png"),dpi=150); plt.close(fig)
for lab,m,e in it: print(f"{lab}: {m:+.3f} ± {e:.3f}")

# C. retrain: simple grouped bars + relabel schematic crop
d=pd.read_csv(os.path.join(R,"finetune2_combined.csv"))
w=d.pivot_table(index=["run","p"],columns="condition",values="ood_success").reset_index()
grp=[("p ≤ 0.25 %",w.p<=.0025),("p = 0.5 %",w.p==.005),("p ≥ 1 %",w.p>=.01)]
conds=[("ft_blind","Any reached cell","#9cc3ee"),("ft_cover","Rarely-seen cells","#1baf7a"),("ft_her","Non-corner cells (HER)","#2a78d6")]
fig,ax=plt.subplots(figsize=(8.6,5.0)); X=np.arange(3); W=.26
for j,(c,lab,col) in enumerate(conds):
    v=[(w[c]-w.ft_orig)[m].mean() for _,m in grp]
    ax.bar(X+(j-1)*W,v,W*.92,color=col,label=lab)
    for xx,vv in zip(X+(j-1)*W,v): ax.text(xx,max(vv,0)+.004,f"{vv:+.2f}",ha="center",fontsize=13,color=INK)
    print(lab,[round(z,3) for z in v])
ax.axhline(0,color="#7d7c77",lw=1); ax.set_xticks(X,[g for g,_ in grp]); ax.grid(axis="x",visible=False)
ax.set_ylabel("OOD success gain\nvs plain fine-tune"); ax.set_ylim(-.03,.17)
ax.legend(frameon=False,fontsize=14,loc="upper right",title="relabel goal to:",title_fontsize=14)
fig.tight_layout(); fig.savefig(os.path.join(OUT,"retrain_bars.png"),dpi=150); plt.close(fig)
im=Image.open(os.path.join(P_ROOT,"figures","relabel_illustration.png")); print(im.size)
im.crop((0,110,1240,720)).save(os.path.join(OUT,"relabel_pair.png"))
