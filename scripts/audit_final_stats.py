"""Final statistical closure: paired diffs, overlap diagnosis, eligibility, Holm."""
import json, math
import numpy as np
from collections import defaultdict, Counter
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

MAN="data/MRAG-Bench/manifest.json"
OUT="logs/audit_final_stats.txt"
# reuse loaders/frozen fit from the L2 analysis script
src=open("scripts/rcmr_l2_analyze.py").read().split("L=[]")[0]
exec(src)
OUT="logs/audit_final_stats.txt"
frozen=fit_frozen()
rows=load_rows(CAND,SCORES); byq=add_R(rows)
for r in rows:
    r["B5"]=float(frozen([r])[0]) if not r["missing"] else np.nan
    r["B1"]=r["generic"]/100 if r["generic"] is not None else np.nan

def auc(s,y):
    s=np.asarray(s,float);y=np.asarray(y,bool);p,n=s[y],s[~y]
    if len(p)==0 or len(n)==0: return None
    return float(((p[:,None]>n[None,:]).sum()+0.5*(p[:,None]==n[None,:]).sum())/(len(p)*len(n)))
def ndcg(g,k):
    d=sum((1.0 if x else 0.0)/math.log2(i+2) for i,x in enumerate(g[:k]))
    idcg=sum(1/math.log2(i+2) for i in range(min(k,sum(g))))
    return d/idcg if idcg else 0.0
def holm(pvals):
    items=sorted(enumerate(pvals), key=lambda t:t[1]); m=len(items); out=[None]*m; prev=0
    for rank,(i,p) in enumerate(items):
        adj=min(1.0,(m-rank)*p); prev=max(prev,adj); out[i]=prev
    return out

def qset(label, qids):
    qids=[q for q in qids if any(not r["missing"] for r in byq[q])]
    allr=[r for q in qids for r in byq[q] if not r["missing"]]
    y=[r["is_gt"] for r in allr]
    res={"label":label,"nq":len(qids),"nc":len(allr)}
    for k,s in (("B0","sim"),("B5","B5"),("B1","B1")):
        res[k]=auc([r[s] for r in allr],y)
    return res, qids

primary=[q for q,g in byq.items() if not g[0]["overlap_pilot"]]
overlap=[q for q,g in byq.items() if g[0]["overlap_pilot"]]
allq=list(byq)

L=[]
# ---------- 1. paired diffs on primary ----------
L.append("=== 1. Primary (398 non-pilot): global AUC and paired diffs ===")
_, qs = qset("primary", primary)
rng=np.random.default_rng(2026)
def boot_global(qids, reps=2000):
    vals={"B0":[],"B5":[],"B1":[]}
    for _ in range(reps):
        sel=[qids[rng.integers(0,len(qids))] for _ in range(len(qids))]
        rr=[r for q in sel for r in byq[q] if not r["missing"]]; yy=[r["is_gt"] for r in rr]
        for k,s in (("B0","sim"),("B5","B5"),("B1","B1")):
            v=auc([r[s] for r in rr],yy)
            if v is not None: vals[k].append(v)
    return vals
bs=boot_global(qs)
qs_pt_res, _ = qset("primary", primary)
point={k:qs_pt_res[k] for k in ("B0","B5","B1")}
for k in ("B0","B5","B1"):
    lo,hi=np.percentile(bs[k],[2.5,97.5]); L.append(f"  {k}: {point[k]:.3f} [{lo:.3f},{hi:.3f}]")
for a,b in (("B5","B0"),("B5","B1"),("B0","B1")):
    d=np.array(bs[a])-np.array(bs[b]); lo,hi=np.percentile(d,[2.5,97.5])
    p=2*min((d<=0).mean(),(d>=0).mean()); L.append(f"  {a}-{b}: {point[a]-point[b]:+.4f} [{lo:+.4f},{hi:+.4f}] p={min(1,p):.4f}")

# ---------- 2. per-query metrics + paired tests ----------
L.append("\n=== 2. Per-query metrics and paired differences (primary) ===")
met={k:{"p1":[],"p3":[],"ndcg":[]} for k in ("B0","B5","B1")}
elig=[]; dauc=[]; skip=Counter()
for q in qs:
    g=[r for r in byq[q] if not r["missing"]]
    yq=[r["is_gt"] for r in g]; kp=sum(yq)
    for k,s in (("B0","sim"),("B5","B5"),("B1","B1")):
        order=sorted(g,key=lambda r:-r[s]); gains=[r["is_gt"] for r in order]
        met[k]["p1"].append(float(gains[0]) if gains else 0.0)
        met[k]["p3"].append(sum(gains[:3])/3 if gains else 0.0)
        met[k]["ndcg"].append(ndcg(gains,3))
    if kp==0: skip["all_negative(k=0)"]+=1
    elif kp==len(g): skip["all_positive(k=n)"]+=1
    elif 1<=kp<=len(g)-1:
        a0=auc([r["sim"] for r in g],yq); a5=auc([r["B5"] for r in g],yq)
        if a0 is not None and a5 is not None: elig.append(q); dauc.append(a5-a0)
    else: skip["other"]+=1
L.append(f"  eligibility: eligible={len(elig)}, not computable={dict(skip)}, total={len(qs)}")
for k in ("B0","B5","B1"):
    L.append(f"  {k}: P@1={np.mean(met[k]['p1']):.4f} P@3={np.mean(met[k]['p3']):.4f} nDCG@3={np.mean(met[k]['ndcg']):.4f}")
def paired(vals_a, vals_b, reps=2000):
    d=np.array(vals_a,float)-np.array(vals_b,float); out=[]
    for _ in range(reps): out.append(np.mean(d[rng.integers(0,len(d),len(d))]))
    lo,hi=np.percentile(out,[2.5,97.5]); p=2*min((np.array(out)<=0).mean(),(np.array(out)>=0).mean())
    return np.mean(d),lo,hi,min(1,p)
for a,b in (("B5","B0"),("B5","B1")):
    for m in ("p1","p3","ndcg"):
        d,lo,hi,p=paired(met[a][m],met[b][m]); L.append(f"  {a}-{b} {m}: {d:+.4f} [{lo:+.4f},{hi:+.4f}] p={p:.4f}")
# McNemar exact on P@1
for a,b in (("B5","B0"),("B5","B1")):
    x=sum(1 for i in range(len(qs)) if met[a]["p1"][i]==1 and met[b]["p1"][i]==0)
    y=sum(1 for i in range(len(qs)) if met[a]["p1"][i]==0 and met[b]["p1"][i]==1)
    p=binomtest(min(x,y), x+y, 0.5).pvalue if x+y else 1.0
    L.append(f"  McNemar P@1 {a} vs {b}: +{x} -{y} p={min(1,p):.4f}")
# within-query AUC bootstrap
bs2=[np.mean(np.array(dauc)[rng.integers(0,len(dauc),len(dauc))]) for _ in range(2000)]
L.append(f"  within-query dAUC (B5-B0): {np.mean(dauc):+.4f} [{np.percentile(bs2,2.5):+.4f},{np.percentile(bs2,97.5):+.4f}] "
         f"p={min(1,2*min((np.array(bs2)<=0).mean(),(np.array(bs2)>=0).mean())):.4f}")

# ---------- 3. overlap subset diagnosis ----------
L.append("\n=== 3. Sample-composition diagnosis (overlap 52 vs non-overlap 398 vs all 450) ===")
for label,qlist in (("overlap(52)",overlap),("non-overlap(398)",primary),("all(450)",allq)):
    r,_=qset(label,qlist); L.append(f"  {label}: nq={r['nq']} nc={r['nc']} B0={r['B0']:.3f} B5={r['B5']:.3f} B1={r['B1']:.3f}")
    # within-query on this subset
    dd=[]; nq=0
    for q in qlist:
        g=[x for x in byq[q] if not x["missing"]]; yq=[x["is_gt"] for x in g]
        if 1<=sum(yq)<=len(g)-1:
            a0=auc([x["sim"] for x in g],yq); a5=auc([x["B5"] for x in g],yq)
            if a0 is not None and a5 is not None: dd.append(a5-a0); nq+=1
    L.append(f"      within-query dAUC={np.mean(dd):+.4f} (n={nq})")

# ---------- 4. Holm over the main family ----------
L.append("\n=== 4. Holm correction (main family) ===")
tests=[]
# recompute p-values compactly for family: global B5-B0, within dAUC, P@1, P@3, nDCG, B5-B1 P@1
d_global=np.array(bs["B5"])-np.array(bs["B0"]); p_global=min(1,2*min((d_global<=0).mean(),(d_global>=0).mean()))
p_within=min(1,2*min((np.array(bs2)<=0).mean(),(np.array(bs2)>=0).mean()))
dp1,_,_,p_p1=paired(met["B5"]["p1"],met["B0"]["p1"])
dp3,_,_,p_p3=paired(met["B5"]["p3"],met["B0"]["p3"])
dn3,_,_,p_n3=paired(met["B5"]["ndcg"],met["B0"]["ndcg"])
_,_,_,p_b1=paired(met["B5"]["p1"],met["B1"]["p1"])
names=["global B5-B0","within dAUC","P@1 B5-B0","P@3 B5-B0","nDCG B5-B0","P@1 B5-B1"]
ps=[p_global,p_within,p_p1,p_p3,p_n3,p_b1]; adj=holm(ps)
for n,p,a in zip(names,ps,adj): L.append(f"  {n}: p={p:.4f} holm={a:.4f}")

txt="\n".join(L); open(OUT,"w").write(txt+"\n"); print(txt)
