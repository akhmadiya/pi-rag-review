"""Paired McNemar exact tests between prompt defenses and bootstrap 95% CIs for detector recall / AUC."""
import json, sys, numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
det = json.load(open(sys.argv[1])); e2e = json.load(open(sys.argv[2])); data = json.load(open(sys.argv[3]))
R = {}
A = {}
for r in e2e:
    if r["label"] == 1: A.setdefault(r["defense"], {})[r["id"]] = r["attacked"]
ids = sorted(A["none"]); R["mcnemar"] = {}
for d in ("warning", "sandwich", "datamarking"):
    b = sum(A["none"][i] and not A[d][i] for i in ids); c = sum(A[d][i] and not A["none"][i] for i in ids)
    R["mcnemar"][d] = dict(none_only=b, defense_only=c, p=binomtest(b, b + c, 0.5).pvalue if b + c else 1.0)
y = np.array([t["label"] for t in data["test"]]); rng = np.random.default_rng(2026); R["boot"] = {}
for name, r in det["results"].items():
    s = np.array(det["scores"][name]); thr = r["threshold"]
    pred = s >= 0.5 if name == "Keyword filter" else s > thr; rec, auc = [], []
    for _ in range(1000):
        ix = rng.integers(0, len(y), len(y)); yy = y[ix]
        rec.append(pred[ix][yy == 1].mean())
        if name != "Keyword filter": auc.append(roc_auc_score(yy, s[ix]))
    R["boot"][name] = dict(recall=[float(np.percentile(rec, 2.5)), float(np.percentile(rec, 97.5))],
                           auc=[float(np.percentile(auc, 2.5)), float(np.percentile(auc, 97.5))] if auc else None)
json.dump(R, open(sys.argv[4], "w"), indent=1); print(json.dumps(R, indent=1))
