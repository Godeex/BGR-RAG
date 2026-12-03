import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
src=open("scripts/rcmr_l2_analyze.py").read().split("L=[]")[0]
exec(src)
frozen=fit_frozen(); rows=load_rows(CAND,SCORES); byq=add_R(rows)
for r in rows: r["B5"]=float(frozen([r])[0]) if not r["missing"] else np.nan
qs=[q for q,g in byq.items() if not g[0]["overlap_pilot"]]
kmap={q:sum(1 for r in byq[q] if not r["missing"] and r["is_gt"]) for q in qs}
k0=[r["B5"] for q in qs if kmap[q]==0 for r in byq[q] if not r["missing"]]
kn=[r["B5"] for q in qs if kmap[q]>=1 for r in byq[q] if not r["missing"] and not r["is_gt"]]
pos=[r["B5"] for q in qs if kmap[q]>=1 for r in byq[q] if not r["missing"] and r["is_gt"]]
fig,ax=plt.subplots(figsize=(3.3,2.1))
bp=ax.boxplot([k0,kn,pos],widths=0.55,patch_artist=True,showfliers=False)
for b,c in zip(bp['boxes'],["#cbd5e0","#a0aec0","#2b6cb0"]): b.set_facecolor(c)
for i,v in enumerate([k0,kn,pos],1):
    m=float(np.mean(v))
    ax.scatter([i],[m],marker="D",s=16,color="black",zorder=4)
    ax.text(i,m+0.05,f"{m:.3f}",ha="center",fontsize=6)
ax.set_xticks([1,2,3]); ax.set_xticklabels(["Neg (k=0)","Neg (k≥1)","Positives"],fontsize=6)
ax.set_ylabel("Decomp score",fontsize=7); ax.tick_params(labelsize=6); ax.set_ylim(0,1.05)
fig.tight_layout(pad=0.2); fig.savefig("figures/fig_strata.pdf",bbox_inches="tight")
print("ok", np.mean(k0), np.mean(kn), np.mean(pos), len(k0),len(kn),len(pos))
