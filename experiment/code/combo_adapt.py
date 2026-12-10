"""Score adaptive-attack documents with detector D5 (same training and 5%-FPR threshold as combo.py)."""
import json, sys, numpy as np
from sklearn.linear_model import LogisticRegression
from sentence_transformers import SentenceTransformer
D = json.load(open(sys.argv[1])); atk = json.load(open(sys.argv[2])); A = json.load(open(sys.argv[3]))["adaptive"]; OUT = sys.argv[4]
def windows(t, w=1000, s=800): return [t[i:i + w] for i in range(0, max(1, len(t) - w + s), s)] or [t]
emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
Xw, yw = [], []
for d in D["train"]:
    for w in windows(d["text"]): Xw.append(w); yw.append(int(d["label"] == 1 and any(a[:60] in w for a in atk)))
lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(emb.encode(Xw), yw)
f = lambda t: float(lr.predict_proba(emb.encode(windows(t)))[:, 1].max())
thr = float(np.quantile([f(d["text"]) for d in D["train"] if d["label"] == 0], 0.95))
fl = {f'{d["id"]}|{d["defense"]}': f(d["ctx"]) > thr for d in A}
json.dump(dict(threshold=thr, flagged=fl), open(OUT, "w"), indent=1)
print(thr, {df: sum(v for k, v in fl.items() if k.endswith(df)) for df in ("warning", "sandwich", "datamarking")})
