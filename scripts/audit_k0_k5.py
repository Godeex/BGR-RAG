"""Stratified removal: is the 398 pooled advantage driven by k=0 or k=5 questions?"""
import json, math
import numpy as np

OUT="logs/audit_k0_k5.txt"
src=open("scripts/rcmr_l2_analyze.py").read().split("L=[]")[0]
exec(src)
OUT="logs/audit_k0_k5.txt"
frozen=fit_frozen(); rows=load_rows(CAND,SCORES); byq=add_R(rows)
for r in rows:
    r["B5"]=float(frozen([r])[0]) if not r["missing"] else np.nan
qs=[q for q,g in byq.items() if not g[0]["overlap_pilot"]]

def kcount(q):
    g=[r for r in byq[q] if not r["missing"]]; return sum(1 for r in g if r["is_gt"]), len(g)

k0=[q for q in qs if kcount(q)[0]==0]
k5=[q for q in qs if kcount(q)[0]==kcount(q)[1]]
elig=[q for q in qs if 1<=kcount(q)[0]<=kcount(q)[1]-1]
print(f"398={len(qs)} k0={len(k0)} k5={len(k5)} eligible={len(elig)} sum={len(k0)+len(k5)+len(elig)}")

def pair_stats(qlist, score):
    G=[]
    for q in qlist:
        g=[r for r in byq[q] if not r["missing"]]
        G.append((np.array([r[score] for r in g if r["is_gt"]],float),
                  np.array([r[score] for r in g if not r["is_gt"]],float)))
    nw=0; within=0.0
    for p,n in G:
        if len(p) and len(n):
            nw+=len(p)*len(n)
            within+=((p[:,None]>n[None,:]).sum()+0.5*(p[:,None]==n[None,:]).sum())
    allpos=np.concatenate([p for p,n in G if len(p)]) if any(len(p) for p,n in G) else np.array([])
    allneg=np.concatenate([n for p,n in G if len(n)]) if any(len(n) for p,n in G) else np.array([])
    ns=np.sort(allneg); less=np.searchsorted(ns,allpos,"left"); eq=np.searchsorted(ns,allpos,"right")-less
    gcmp=(less+0.5*eq).sum(); total=len(allpos)*len(allneg); nc=total-nw
    Ac=(gcmp-within)/nc if nc else float("nan"); Aw=within/nw if nw else float("nan")
    return dict(pooled=gcmp/total if total else float("nan"), nw=nw, Aw=Aw, nc=nc, Ac=Ac,
                npos=len(allpos), nneg=len(allneg))

sets={
 "full398": qs,
 "398_minus_k0 (219)": [q for q in qs if q not in set(k0)],
 "398_minus_k5 (391)": [q for q in qs if q not in set(k5)],
 "eligible212": elig,
}
L=["stratified removal of k=0 / k=5 questions",""]
rng=np.random.default_rng(2028); B=2000
for name,qlist in sets.items():
    d0=pair_stats(qlist,"sim"); d5=pair_stats(qlist,"B5")
    sol_d=d5["pooled"]-d0["pooled"]; sol_c=d5["Ac"]-d0["Ac"]
    bp=[]; bc=[]
    for _ in range(B):
        sel=[qlist[rng.integers(0,len(qlist))] for _ in range(len(qlist))]
        a0=pair_stats(sel,"sim"); a5=pair_stats(sel,"B5")
        bp.append(a5["pooled"]-a0["pooled"]); bc.append(a5["Ac"]-a0["Ac"])
    def ci(a): 
        a=np.array(a); return f"{a.mean():+.4f} [{np.percentile(a,2.5):+.4f},{np.percentile(a,97.5):+.4f}] p={min(1,2*min((a<=0).mean(),(a>=0).mean())):.3f}"
    L.append(f"[{name}] q={len(qlist)} pos={d0['npos']} neg={d0['nneg']} Nc={d0['nc']}")
    L.append(f"  B0 pooled={d0['pooled']:.4f} Ac={d0['Ac']:.4f} | B5 pooled={d5['pooled']:.4f} Ac={d5['Ac']:.4f}")
    L.append(f"  pooled diff  {sol_d:+.4f}  bootstrap {ci(bp)}")
    L.append(f"  cross diff   {sol_c:+.4f}  bootstrap {ci(bc)}")
    L.append("")
txt="\n".join(L); open(OUT,"w").write(txt+"\n"); print(txt)
