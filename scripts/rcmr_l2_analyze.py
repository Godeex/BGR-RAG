"""L2 confirm analysis: global AUC, within-query ranking, AUC-P@1 relation, B5 vs B1."""
import json, math
import numpy as np
from collections import defaultdict, Counter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

MAN="data/MRAG-Bench/manifest.json"
CAND="logs/rcmr_l2_candidates.jsonl"; SCORES="logs/rcmr_l2_scores.jsonl"
EMB="logs/mrag_dino_emb.npz"
P0C="logs/rcmr_p0_candidates.jsonl"; P0S="logs/rcmr_p0_scores.jsonl"
OUT="logs/rcmr_l2_analysis.txt"

man=json.load(open(MAN)); by={q["id"]:q for q in man["questions"]}
z=np.load(EMB,allow_pickle=True); emb,order=z["emb"],list(z["order"]); idx={h:i for i,h in enumerate(order)}

def load_rows(cand_path, score_path):
    C=[json.loads(l) for l in open(cand_path)]
    S={(r["qid"],r["candidate"]):r for r in (json.loads(l) for l in open(score_path))}
    out=[]
    for c in C:
        s=S.get((c["qid"],c["candidate"]))
        if not s: continue
        mis = s.get("missing")
        if mis is None:
            mis = not s.get("ok", False)
        r={**c,**{k:s.get(k) for k in ("generic","E","S","A")},"missing":mis}
        r["sim"]=float(emb[idx[by[c["qid"]]["query"]]]@emb[idx[c["candidate"]]]) if c["candidate"] in idx else np.nan
        out.append(r)
    return out

def add_R(rows):
    byq=defaultdict(list)
    for r in rows: byq[r["qid"]].append(r)
    for q,g in byq.items():
        V=np.array([[x["E"]/100,x["S"]/100,x["A"]/100] for x in g])
        for i,x in enumerate(g):
            m=np.delete(V,i,axis=0).mean(axis=0); v=V[i]
            x["R"]=(float(v@m/((np.linalg.norm(v)*np.linalg.norm(m))+1e-9))+1)/2
    return byq

def fit_frozen():
    rows=load_rows(P0C,P0S); byq=add_R(rows)
    dev=[r for r in rows if r["split"]=="dev" and not r["missing"]]
    X=np.array([[r["E"],r["S"],r["A"],r["R"]] for r in dev],float); y=np.array([r["is_gt"] for r in dev],int)
    s=StandardScaler().fit(X); clf=LogisticRegression(C=1.0,max_iter=1000).fit(s.transform(X),y)
    return lambda rr: clf.predict_proba(s.transform(np.array([[x["E"],x["S"],x["A"],x["R"]] for x in rr],float)))[:,1]

frozen=fit_frozen()
rows=load_rows(CAND,SCORES); byq=add_R(rows)
for r in rows:
    if not r["missing"]: r["B5"]=float(frozen([r])[0])
    else: r["B5"]=np.nan
    r["B1"]=r["generic"]/100 if r["generic"] is not None else np.nan

def auc(s,y):
    s=np.asarray(s,float);y=np.asarray(y,bool);p,n=s[y],s[~y]
    if len(p)==0 or len(n)==0: return None
    return float(((p[:,None]>n[None,:]).sum()+0.5*(p[:,None]==n[None,:]).sum())/(len(p)*len(n)))
def ndcg(g,k):
    d=sum((1.0 if x else 0.0)/math.log2(i+2) for i,x in enumerate(g[:k]))
    idcg=sum(1/math.log2(i+2) for i in range(min(k,sum(g))))
    return d/idcg if idcg else 0.0
def spearman(x,y):
    rx=np.argsort(np.argsort(x)).astype(float); ry=np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx,ry)[0,1])

L=[]
for label, sel in [("PRIMARY (398 non-pilot)", lambda r: not r["overlap_pilot"]),
                   ("SENSITIVITY (all 450)", lambda r: True)]:
    qs=[q for q,g in byq.items() if sel(g[0])]
    missing_c=sum(1 for r in rows if sel(r) and r["missing"])
    excluded_q=[q for q in qs if sum(1 for r in byq[q] if r["missing"])>=2]
    qs=[q for q in qs if q not in set(excluded_q)]
    L.append(f"\n=== {label} === questions={len(qs)} candidates={sum(len(byq[q]) for q in qs)} "
             f"missing_candidates={missing_c} excluded_questions={len(excluded_q)}")
    # global AUC
    allr=[r for q in qs for r in byq[q] if not r["missing"]]
    y=[r["is_gt"] for r in allr]
    L.append(f"global AUC: B0={auc([r['sim'] for r in allr],y):.3f} "
             f"B5={auc([r['B5'] for r in allr],y):.3f} B1={auc([r['B1'] for r in allr],y):.3f}")
    # per-query metrics
    p1={k:[] for k in ("B0","B5","B1")}; p3={k:[] for k in ("B0","B5","B1")}; n3={k:[] for k in ("B0","B5","B1")}
    dauc=[]; dp1=[]
    for q in qs:
        g=[r for r in byq[q] if not r["missing"]]
        yq=[r["is_gt"] for r in g]
        for k,s in (("B0","sim"),("B5","B5"),("B1","B1")):
            order=sorted(g,key=lambda r:-r[s]); gains=[r["is_gt"] for r in order]
            p1[k].append(gains[0] if gains else 0.0); p3[k].append(sum(gains[:3])/3 if gains else 0.0)
            n3[k].append(ndcg(gains,3))
        if 1<=sum(yq)<=len(g)-1:
            a0=auc([r["sim"] for r in g],yq); a5=auc([r["B5"] for r in g],yq)
            if a0 is not None and a5 is not None:
                dauc.append(a5-a0)
                top0=max(g,key=lambda r:r["sim"]); top5=max(g,key=lambda r:r["B5"])
                dp1.append((1.0 if top5["is_gt"] else 0.0)-(1.0 if top0["is_gt"] else 0.0))
    L.append(f"P@1: B0={np.mean(p1['B0']):.3f} B5={np.mean(p1['B5']):.3f} B1={np.mean(p1['B1']):.3f}")
    L.append(f"P@3: B0={np.mean(p3['B0']):.3f} B5={np.mean(p3['B5']):.3f} B1={np.mean(p3['B1']):.3f}")
    L.append(f"nDCG@3: B0={np.mean(n3['B0']):.3f} B5={np.mean(n3['B5']):.3f} B1={np.mean(n3['B1']):.3f}")
    L.append(f"query-AUC eligible={len(dauc)}; mean dAUC={np.mean(dauc):+.4f}; "
             f"mean dP@1={np.mean(dp1):+.4f}; Spearman(dAUC,dP@1)={spearman(dauc,dp1):+.3f}")
    L.append(f"quadrants (dAUC>0,dP@1>0): {dict(Counter((d>0,p>0) for d,p in zip(dauc,dp1)))}")
    # bootstrap by question
    if len(dauc)>2:
        rng=np.random.default_rng(5); bs=[]
        idxs=np.arange(len(dauc))
        for _ in range(1000):
            ii=rng.choice(idxs,len(idxs),replace=True); bs.append(np.mean(np.array(dauc)[ii]))
        L.append(f"dAUC bootstrap 95% CI [{np.percentile(bs,2.5):+.4f},{np.percentile(bs,97.5):+.4f}]")
    # interpretation
    d_auc=np.mean(dauc) if dauc else 0.0
    d_p1=np.mean(p1['B5'])-np.mean(p1['B0'])
    if d_auc>0 and d_p1<=0: verdict="AUC up, P@1 not -> no head transfer (original L2)"
    elif d_auc<=0 and d_p1<=0: verdict="neither improves -> original L2 not replicated"
    elif d_auc<=0 and d_p1>0: verdict="P@1 up, AUC not -> global metric insufficient"
    else: verdict="both up -> original L2 needs revision"
    L.append(f"interpretation: {verdict}")
    L.append(f"B5 vs B1 P@1 delta={np.mean(p1['B5'])-np.mean(p1['B1']):+.4f}; "
             f"nDCG delta={np.mean(n3['B5'])-np.mean(n3['B1']):+.4f}")
txt="\n".join(L); open(OUT,"w").write(txt+"\n"); print(txt)
