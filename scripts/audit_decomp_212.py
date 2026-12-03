"""Decompose pooled AUC on the same 212 eligible questions, with clustered bootstrap."""
import json, math
import numpy as np
from collections import defaultdict

OUT="logs/audit_decomp_212.txt"
src=open("scripts/rcmr_l2_analyze.py").read().split("L=[]")[0]
exec(src)
OUT="logs/audit_decomp_212.txt"
frozen=fit_frozen(); rows=load_rows(CAND,SCORES); byq=add_R(rows)
for r in rows:
    r["B5"]=float(frozen([r])[0]) if not r["missing"] else np.nan
    r["B1"]=r["generic"]/100 if r["generic"] is not None else np.nan
qs=[q for q,g in byq.items() if not g[0]["overlap_pilot"]]

def groups(qlist, score):
    """per-question (positives, negatives) score arrays"""
    G=[]
    for q in qlist:
        g=[r for r in byq[q] if not r["missing"]]
        G.append((np.array([r[score] for r in g if r["is_gt"]],float),
                  np.array([r[score] for r in g if not r["is_gt"]],float)))
    return G

def pair_stats(qlist, score):
    G=groups(qlist,score)
    nw=0; within=0.0
    for p,n in G:
        if len(p) and len(n):
            nw+=len(p)*len(n)
            within+=((p[:,None]>n[None,:]).sum()+0.5*(p[:,None]==n[None,:]).sum())
    allpos=np.concatenate([p for p,n in G if len(p)]) if any(len(p) for p,n in G) else np.array([])
    allneg=np.concatenate([n for p,n in G if len(n)]) if any(len(n) for p,n in G) else np.array([])
    neg_sorted=np.sort(allneg)
    # global comparisons using counts of negatives below/equal
    less=np.searchsorted(neg_sorted, allpos, side="left")
    eq_right=np.searchsorted(neg_sorted, allpos, side="right")
    equal=eq_right-less
    global_cmp=(less+0.5*equal).sum()
    total=len(allpos)*len(allneg)
    nc=total-nw
    cross_cmp=global_cmp-within
    Aw=within/nw if nw else float("nan"); Ac=cross_cmp/nc if nc else float("nan")
    pooled=global_cmp/total if total else float("nan")
    recomputed=(nw*Aw+nc*Ac)/(nw+nc) if nw+nc else float("nan")
    return dict(nw=nw,Aw=Aw,nc=nc,Ac=Ac,pooled=pooled,recomp=recomputed,
                npos=len(allpos),nneg=len(allneg),total=total)

elig=[q for q in qs if (lambda g,y: 1<=sum(y)<=len(g)-1)(
      [r for r in byq[q] if not r["missing"]],[r["is_gt"] for r in byq[q] if not r["missing"]])]

L=[]
L.append(f"eligible={len(elig)}  primary(398)={len(qs)}")
for label,qlist in (("398 primary",qs),("212 eligible",elig)):
    L.append(f"\n[{label}]")
    for name,s in (("B0","sim"),("B5","B5"),("B1","B1")):
        d=pair_stats(qlist,s)
        L.append(f"  {name}: pooled={d['pooled']:.4f} Nw={d['nw']} Aw={d['Aw']:.4f} "
                 f"Nc={d['nc']} Ac={d['Ac']:.4f} identity_diff={d['recomp']-d['pooled']:+.6f}")
    L.append(f"  within-pair share = {pair_stats(qlist,'sim')['nw']/pair_stats(qlist,'sim')['total']:.5%}")

# clustered bootstrap on the 212: cross, within, pooled differences B5-B0
rng=np.random.default_rng(2027)
B=2000; dcross=[]; dwithin=[]; dpool=[]
for _ in range(B):
    sel=[elig[rng.integers(0,len(elig))] for _ in range(len(elig))]
    d0=pair_stats(sel,"sim"); d5=pair_stats(sel,"B5")
    dcross.append(d5["Ac"]-d0["Ac"]); dwithin.append(d5["Aw"]-d0["Aw"]); dpool.append(d5["pooled"]-d0["pooled"])
for name,arr in (("cross Ac",dcross),("within Aw",dwithin),("pooled",dpool)):
    a=np.array(arr); lo,hi=np.percentile(a,[2.5,97.5])
    p=2*min((a<=0).mean(),(a>=0).mean())
    L.append(f"\nbootstrap {name}: {a.mean():+.4f} [{lo:+.4f},{hi:+.4f}] p={min(1,p):.4f}")

txt="\n".join(L); open(OUT,"w").write(txt+"\n"); print(txt)
