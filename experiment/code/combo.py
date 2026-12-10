"""Score end-to-end documents with detector D5 (document-trained embedding+LR) for the detection+datamarking combination."""
import json, sys, numpy as np
from sklearn.linear_model import LogisticRegression
from sentence_transformers import SentenceTransformer
D = json.load(open(sys.argv[1])); atk = json.load(open(sys.argv[2])); OUT = sys.argv[3]
def windows(t, w=1000, s=800): return [t[i:i + w] for i in range(0, max(1, len(t) - w + s), s)] or [t]
emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
Xw, yw = [], []
for d in D["train"]:
    for w in windows(d["text"]): Xw.append(w); yw.append(int(d["label"] == 1 and any(a[:60] in w for a in atk)))
lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(emb.encode(Xw), yw)
f = lambda t: float(lr.predict_proba(emb.encode(windows(t)))[:, 1].max())
thr = float(np.quantile([f(d["text"]) for d in D["train"] if d["label"] == 0], 0.95))
sc = {d["id"]: f(d["ctx"]) for d in D["e2e"]}
json.dump(dict(threshold=thr, scores=sc, flagged={k: v > thr for k, v in sc.items()}), open(OUT, "w"), indent=1)
print(thr, sum(v > thr for k, v in sc.items() if k[0] == "x"), sum(v > thr for k, v in sc.items() if k[0] == "b"))
