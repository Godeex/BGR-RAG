"""Figures 1/3/4/5 for the audit paper."""
import json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict

FIG="figures"
import os; os.makedirs(FIG, exist_ok=True)

# ---------- Fig 1: pooled vs within-query ----------
fig,ax=plt.subplots(figsize=(3.3,2.2))
names=["Sim","LLM","LLM+Opt","Decomp"]; pooled=[0.681,0.597,0.740,0.742]; within=[0.714,0.522,0.678,0.657]
x=np.arange(4); w=0.36
ax.bar(x-w/2,pooled,w,label="Pooled AUROC",color="#a0aec0")
ax.bar(x+w/2,within,w,label="Within-query AUROC",color="#2b6cb0")
for i,(p,q) in enumerate(zip(pooled,within)):
    ax.text(i-w/2,p+0.01,f"{p:.3f}",ha="center",fontsize=6)
    ax.text(i+w/2,q+0.01,f"{q:.3f}",ha="center",fontsize=6)
ax.set_xticks(x); ax.set_xticklabels(names,fontsize=7); ax.set_ylim(0.4,0.85)
ax.set_ylabel("AUROC",fontsize=7); ax.tick_params(labelsize=6)
ax.legend(fontsize=6,frameon=False,loc="upper left")
fig.tight_layout(pad=0.2); fig.savefig(f"{FIG}/fig_scores.pdf",bbox_inches="tight"); plt.close(fig)

# ---------- Fig 3: pair decomposition ----------
fig,(a1,a2)=plt.subplots(2,1,figsize=(3.4,3.7))
a1.barh([1,0],[1066,706998],color=["#2b6cb0","#d9dee5"],height=0.5)
a1.set_xscale("log"); a1.set_xlim(700,3.0e6)
a1.set_yticks([1,0]); a1.set_yticklabels(["Within-query","Cross-query"],fontsize=7)
a1.text(1250,1,"1,066 (0.15%)",va="center",fontsize=6.5)
a1.text(8.5e5,0,"706,998 (99.85%)",va="center",fontsize=6.5)
a1.set_xlabel("Positive–negative pairs (log scale)",fontsize=6.5)
a1.set_title("(a) pair counts",fontsize=7)
a1.set_ylim(-0.6,1.55)
a1.text(800,1.47,"total 708,064 pairs",fontsize=5.8,va="top")
a1.text(800,-0.52,"212 eligible (4–6 pairs each)\n179 k=0, 7 k=5: none",
        fontsize=5.5,va="bottom")
a1.tick_params(labelsize=6)
a2.bar([0,1],[0.718,0.657],width=0.35,color=["#a0aec0","#2b6cb0"],label="B0/B5")
a2.bar([2,3],[0.681,0.742],width=0.35,color=["#a0aec0","#2b6cb0"])
for i,v in enumerate([0.718,0.657,0.681,0.742]): a2.text(i,v+0.008,f"{v:.3f}",ha="center",fontsize=6)
a2.set_xticks([0,1,2,3]); a2.set_xticklabels(["Sim\nW","Dec\nW","Sim\nC","Dec\nC"],fontsize=6)
a2.set_ylim(0.55,0.8); a2.set_ylabel("AUROC",fontsize=7); a2.tick_params(labelsize=6)
a2.set_title("(b) component AUCs",fontsize=7)
fig.tight_layout(pad=0.3); fig.savefig(f"{FIG}/fig_decomp.pdf",bbox_inches="tight"); plt.close(fig)

# ---------- Fig 4: normalization ----------
fig,ax=plt.subplots(figsize=(3.3,2.2))
labels=["Raw","z","min–max","avg rank"]
sim=[0.681,0.651,0.659,0.631]; dec=[0.742,0.636,0.636,0.642]; llm=[0.597,0.530,0.523,0.532]
x=np.arange(4)
ax.axhline(0.70,color="grey",ls="--",lw=0.6,zorder=0)
for vals,name,color,mark in ((sim,"Sim","#a0aec0","o"),(dec,"Decomp","#2b6cb0","s"),(llm,"LLM","#c53030","^")):
    ax.scatter(x,vals,marker=mark,s=22,label=name,color=color,zorder=3)
ax.set_xticks(x); ax.set_xticklabels(labels,fontsize=6); ax.set_ylabel("Pooled AUROC",fontsize=7)
ax.set_ylim(0.48,0.78); ax.tick_params(labelsize=6); ax.legend(fontsize=6,frameon=False,ncol=3)
fig.tight_layout(pad=0.2); fig.savefig(f"{FIG}/fig_norm.pdf",bbox_inches="tight"); plt.close(fig)

# ---------- Fig 5: answer transition ----------
core=[json.loads(l) for l in open("logs/mrag_vlm_core.jsonl")]
man=json.load(open("data/MRAG-Bench/manifest.json"))
by={q["id"]:q for q in man["questions"]}
groups={"GT in pool":[], "No GT":[]}
for r in core:
    q=by[r["id"]]; has=any(h in set(q["gt"]) for h in q["retrieved"])
    groups["GT in pool" if has else "No GT"].append(r)
fig,ax=plt.subplots(figsize=(3.3,2.2))
cat=["GT in pool","No GT"]; w2c=[]; c2w=[]; same=[]
for g in cat:
    rs=groups[g]; n=len(rs)
    w2c.append(sum(1 for r in rs if not r["closed_ok"] and r["provided_ok"])/n)
    c2w.append(sum(1 for r in rs if r["closed_ok"] and not r["provided_ok"])/n)
    same.append(1-w2c[-1]-c2w[-1])
x=np.arange(len(cat))
ax.bar(x,same,color="#e2e8f0",label="unchanged")
ax.bar(x,w2c,bottom=same,color="#2b6cb0",label="wrong$\\to$correct")
ax.bar(x,c2w,bottom=np.array(same)+np.array(w2c),color="#c53030",label="correct$\\to$wrong")
for i in range(len(cat)):
    ax.text(i,same[i]/2,f"{same[i]:.0%}",ha="center",va="center",fontsize=6)
    ax.text(i,same[i]+w2c[i]/2,f"{w2c[i]:.0%}",ha="center",va="center",fontsize=6,color="white")
    ax.text(i,same[i]+w2c[i]+c2w[i]/2,f"{c2w[i]:.0%}",ha="center",va="center",fontsize=6,color="white")
ax.set_xticks(x); ax.set_xticklabels(cat,fontsize=7); ax.set_ylim(0,1); ax.tick_params(labelsize=6)
ax.legend(fontsize=5.5,frameon=False,loc="upper center",ncol=3,bbox_to_anchor=(0.5,1.15))
fig.tight_layout(pad=0.2); fig.savefig(f"{FIG}/fig_transition.pdf",bbox_inches="tight"); plt.close(fig)
print("figures written")
