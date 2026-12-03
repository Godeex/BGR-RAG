"""Pre-submission reproducibility and L3 consistency checks."""
import json, math
import numpy as np
from collections import Counter
from sklearn.metrics import roc_auc_score

OUT="logs/audit_repro_check.txt"
src=open("scripts/rcmr_l2_analyze.py").read().split("L=[]")[0]
exec(src)
OUT="logs/audit_repro_check.txt"
frozen=fit_frozen(); rows=load_rows(CAND,SCORES); byq=add_R(rows)
for r in rows:
    r["B5"]=float(frozen([r])[0]) if not r["missing"] else np.nan
    r["B1"]=r["generic"]/100 if r["generic"] is not None else np.nan
qs=[q for q,g in byq.items() if not g[0]["overlap_pilot"]]

L=[]
def auc_manual(s,y):
    s=np.asarray(s,float);y=np.asarray(y,bool);p,n=s[y],s[~y]
    if len(p)==0 or len(n)==0: return None
    return float(((p[:,None]>n[None,:]).sum()+0.5*(p[:,None]==n[None,:]).sum())/(len(p)*len(n)))

# 1. independent recomputation with sklearn
L.append("=== 1. independent recomputation (sklearn roc_auc_score) ===")
for name,s in (("B0","sim"),("B5","B5"),("B1","B1")):
    rr=[r for q in qs for r in byq[q] if not r["missing"]]
    y=[r["is_gt"] for r in rr]; sc=[r[s] for r in rr]
    L.append(f"  {name}: manual={auc_manual(sc,y):.4f} sklearn={roc_auc_score(y,sc):.4f}")

# 2. P@1/P@3/nDCG independent recomputation
L.append("\n=== 2. P@K/nDCG recomputation (398) ===")
def ndcg_manual(g,k):
    d=sum((1.0 if x else 0.0)/math.log2(i+2) for i,x in enumerate(g[:k]))
    idcg=sum(1/math.log2(i+2) for i in range(min(k,sum(g))))
    return d/idcg if idcg else 0.0
for name,s in (("B0","sim"),("B5","B5"),("B1","B1")):
    p1=p3=n3=0.0
    for q in qs:
        g=sorted([r for r in byq[q] if not r["missing"]],key=lambda r:-r[s]); gains=[r["is_gt"] for r in g]
        p1+=gains[0]; p3+=sum(gains[:3])/3; n3+=ndcg_manual(gains,3)
    L.append(f"  {name}: P@1={p1/len(qs):.4f} P@3={p3/len(qs):.4f} nDCG@3={n3/len(qs):.4f}")

# 3. normalization strictly within query: compare per-query z vs global z
L.append("\n=== 3. normalization is within-query (per-query z vs a global z) ===")
allr=[r for q in qs for r in byq[q] if not r["missing"]]
for s in ("sim","B5"):
    v=np.array([r[s] for r in allr]); gz=(v-v.mean())/v.std()
    y=[r["is_gt"] for r in allr]; L.append(f"  global-z pooled AUC {s}: {auc_manual(gz,y):.4f}")
L.append("  (paper reports per-query z: B0 0.651, B5 0.636)")

# 4. invariance with average ranks: within AUC and P@1
L.append("\n=== 4. invariance under average-rank transform ===")
from scipy.stats import rankdata
for name,s in (("B0","sim"),("B5","B5")):
    da=[]; same_p1=0; tot=0
    for q in qs:
        g=[r for r in byq[q] if not r["missing"]]; y=[r["is_gt"] for r in g]
        if not (1<=sum(y)<=len(g)-1): continue
        raw=[r[s] for r in g]; rk=list(rankdata(raw,method="average"))
        a0=auc_manual(raw,y); a1=auc_manual(rk,y)
        if a0 is not None: da.append(a1-a0)
        tot+=1
    L.append(f"  {name}: mean within-AUC change under rank = {np.mean(da):+.6f} (n={tot})")

# 5. multiplicity coverage
L.append("\n=== 5. reported inferential comparisons and Holm families ===")
tests=[("pooled B5-B0",0.026),("within B5-B0",0.033),("P@1 B5-B0",0.334),("P@3 B5-B0",0.589),
       ("nDCG B5-B0",0.290),("P@1 B5-B1",0.052),("pooled B5-B1",0.0001),("within B5-B1",0.0001)]
def holm(ps):
    order=sorted(range(len(ps)),key=lambda i:ps[i]); out=[None]*len(ps); prev=0
    for rank,i in enumerate(order):
        adj=min(1,(len(ps)-rank)*ps[i]); prev=max(prev,adj); out[i]=prev
    return out
adj=holm([p for _,p in tests])
for (n,p),a in zip(tests,adj): L.append(f"  {n:18} p={p:.4f} holm(m=8)={a:.4f}")

# 6. L3 consistency
L.append("\n=== 6. L3 consistency (450) ===")
core=[json.loads(l) for l in open("logs/mrag_vlm_core.jsonl")]
qids=[r["id"] for r in core]
L.append(f"  arms/questions: n={len(qids)}, unique={len(set(qids))}, missing arm keys="
         f"{sum(1 for r in core if not all(k in r for k in ('closed_ok','provided_ok','gt_ok')))}")
man=json.load(open(MAN)); bym={q["id"]:q for q in man["questions"]}
pool_gt=sum(1 for r in core if any(h in set(bym[r["id"]]["gt"]) for h in bym[r["id"]]["retrieved"]))
L.append(f"  questions whose candidate pool contains GT (availability) = {pool_gt}/{len(core)}")
# paired changed-to-correct / changed-to-wrong
c2w=sum(1 for r in core if r["closed_ok"] and not r["provided_ok"])
w2c=sum(1 for r in core if not r["closed_ok"] and r["provided_ok"])
same=len(core)-c2w-w2c
L.append(f"  provided vs closed: changed-to-correct={w2c} ({w2c/len(core):.3f}), "
         f"changed-to-wrong={c2w} ({c2w/len(core):.3f}), unchanged={same/len(core):.3f}")
rng=np.random.default_rng(7)
b_w2c=[]; b_c2w=[]
for _ in range(2000):
    ii=rng.integers(0,len(core),len(core))
    b_w2c.append(np.mean([1 if (not core[i]["closed_ok"] and core[i]["provided_ok"]) else 0 for i in ii]))
    b_c2w.append(np.mean([1 if (core[i]["closed_ok"] and not core[i]["provided_ok"]) else 0 for i in ii]))
L.append(f"  bootstrap 95% CI: w2c [{np.percentile(b_w2c,2.5):.3f},{np.percentile(b_w2c,97.5):.3f}], "
         f"c2w [{np.percentile(b_c2w,2.5):.3f},{np.percentile(b_c2w,97.5):.3f}]")

txt="\n".join(L); open(OUT,"w").write(txt+"\n"); print(txt)
