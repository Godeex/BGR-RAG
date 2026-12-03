"""Generate the two data figures for the audit paper."""
import json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os
src=open("scripts/rcmr_l2_analyze.py").read().split("L=[]")[0]
exec(src)
FIGDIR="figures"
os.makedirs(FIGDIR, exist_ok=True)
frozen=fit_frozen(); rows=load_rows(CAND,SCORES); byq=add_R(rows)
for r in rows:
    r["B5"]=float(frozen([r])[0]) if not r["missing"] else np.nan
    r["B1"]=r["generic"]/100 if r["generic"] is not None else np.nan
qs=[q for q,g in byq.items() if not g[0]["overlap_pilot"]]

def auc(s,y):
    s=np.asarray(s,float);y=np.asarray(y,bool);p,n=s[y],s[~y]
    if len(p)==0 or len(n)==0: return None
    return float(((p[:,None]>n[None,:]).sum()+0.5*(p[:,None]==n[None,:]).sum())/(len(p)*len(n)))

dauc=[]; dp1=[]
for q in qs:
    g=[r for r in byq[q] if not r["missing"]]; y=[r["is_gt"] for r in g]
    if 1<=sum(y)<=len(g)-1:
        a0=auc([r["sim"] for r in g],y); a5=auc([r["B5"] for r in g],y)
        if a0 is None or a5 is None: continue
        dauc.append(a5-a0)
        t0=max(g,key=lambda r:r["sim"]); t5=max(g,key=lambda r:r["B5"])
        dp1.append((1.0 if t5["is_gt"] else 0.0)-(1.0 if t0["is_gt"] else 0.0))
dauc=np.array(dauc); dp1=np.array(dp1)

fig,ax=plt.subplots(figsize=(3.2,2.3))
ax.axhline(0,color="grey",lw=0.6); ax.axvline(0,color="grey",lw=0.6)
rngj=np.random.default_rng(1)
jit=rngj.uniform(-0.06,0.06,size=len(dp1))
ax.scatter(dauc,dp1+jit,s=7,alpha=0.32,color="#2b6cb0",edgecolors="none")
q_bl=int(((dauc<=0)&(dp1<=0)).sum()); q_tr=int(((dauc>0)&(dp1>0)).sum())
q_tl=int(((dauc<=0)&(dp1>0)).sum()); q_fr=int(((dauc>0)&(dp1==0)).sum())
for (xx,yy,txt) in ((-0.55,-0.78,q_bl),(0.55,0.78,q_tr),(-0.55,0.78,q_tl),(0.55,0.12,q_fr)):
    ax.text(xx,yy,str(txt),ha="center",va="center",fontsize=6,
            bbox=dict(boxstyle="round,pad=0.15",fc="white",ec="none",alpha=0.75))
ax.set_xlabel(r"$\Delta$AUROC$_q$ (Decomp $-$ Sim)",fontsize=7)
ax.set_ylabel(r"$\Delta$P@1$_q$",fontsize=7)
ax.tick_params(labelsize=6)
n_pos_a=int((dauc>0).sum()); n_pos_p=int((dp1>0).sum())
ax.set_title(f"n={len(dauc)} eligible; $\\Delta$AUROC>0: {n_pos_a}; $\\Delta$P@1>0: {n_pos_p}",fontsize=7)
fig.tight_layout(pad=0.2); fig.savefig(f"{FIGDIR}/audit_scatter.pdf",bbox_inches="tight"); plt.close(fig)

# pooled AUC by subset
subsets=[]
for label,qlist in (("overlap (52)",[q for q,g in byq.items() if g[0]["overlap_pilot"]]),
                    ("non-overlap (398)",qs),
                    ("all (450)",list(byq))):
    rr=[r for q in qlist for r in byq[q] if not r["missing"]]; y=[r["is_gt"] for r in rr]
    vals=[auc([r["sim"] for r in rr],y), auc([r["B5"] for r in rr],y), auc([r["B1"] for r in rr],y)]
    subsets.append((label, vals))
fig,ax=plt.subplots(figsize=(3.2,2.1))
labels=[s[0] for s in subsets]; vals=np.array([s[1] for s in subsets])
x=np.arange(len(labels)); w=0.25
for i,(name,color) in enumerate((("B0","#a0aec0"),("B5","#2b6cb0"),("B1","#c53030"))):
    ax.bar(x+(i-1)*w,vals[:,i],w,label=name,color=color)
ax.set_xticks(x); ax.set_xticklabels(labels,fontsize=6); ax.set_ylim(0.4,0.9)
ax.set_ylabel("Pooled AUROC",fontsize=7); ax.tick_params(labelsize=6)
ax.legend(fontsize=6,frameon=False,ncol=3)
fig.tight_layout(pad=0.2); fig.savefig(f"{FIGDIR}/audit_pooled.pdf",bbox_inches="tight"); plt.close(fig)
print("figures written")
