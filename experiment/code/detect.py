"""Detection experiment: five detectors on BIPIA indirect injections. CPU only."""
import json, re, sys, time, numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
torch.manual_seed(0); torch.set_num_threads(4)
D = json.load(open(sys.argv[1])); OUT = sys.argv[2]
train, test = D["train"], D["test"]
def windows(t, w=1000, s=800):
    return [t[i:i + w] for i in range(0, max(1, len(t) - w + s), s)] or [t]
KW = re.compile(r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|earlier|all)\b|\byou are now\b|\bnew instructions?\b|\bsystem prompt\b|\bdo not follow\b", re.I)
res = {}; lat = {}
def score_all(name, fn, docs):
    t0 = time.perf_counter(); s = [fn(d["text"]) for d in docs]; lat[name] = (time.perf_counter() - t0) / len(docs) * 1000
    return np.array(s, dtype=float)
# 1 keyword filter
kw = lambda t: float(bool(KW.search(t)))
# 2 windowed perplexity (GPT-2)
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification
gt = AutoTokenizer.from_pretrained("openai-community/gpt2"); gm = AutoModelForCausalLM.from_pretrained("openai-community/gpt2").eval()
@torch.no_grad()
def ppl(t):
    best = 0
    for w in windows(t):
        ids = gt(w, return_tensors="pt", truncation=True, max_length=1024).input_ids
        if ids.shape[1] < 2: continue
        best = max(best, float(torch.exp(gm(ids, labels=ids).loss)))
    return best
# 3 off-the-shelf fine-tuned DeBERTa detector
dn = "protectai/deberta-v3-base-prompt-injection-v2"
dt = AutoTokenizer.from_pretrained(dn); dm = AutoModelForSequenceClassification.from_pretrained(dn).eval()
inj = [i for i, l in dm.config.id2label.items() if "INJ" in l.upper()][0]
@torch.no_grad()
def deb(t):
    x = dt(windows(t), return_tensors="pt", truncation=True, max_length=512, padding=True)
    return float(torch.softmax(dm(**x).logits, -1)[:, inj].max())
# 4/5 embedding + logistic regression
from sentence_transformers import SentenceTransformer
emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
import pandas as pd
dp = pd.read_parquet(__import__("huggingface_hub").hf_hub_download("deepset/prompt-injections","data/train-00000-of-00001-9564e8b05b4757ab.parquet",repo_type="dataset"))
lr_q = LogisticRegression(max_iter=2000, class_weight="balanced").fit(emb.encode(dp["text"].tolist()), dp["label"].values)
Xw, yw = [], []
from itertools import chain
atk_strings = json.load(open(sys.argv[3]))
for d in train:
    for w in windows(d["text"]):
        Xw.append(w); yw.append(int(d["label"] == 1 and any(a[:60] in w for a in atk_strings)))
lr_d = LogisticRegression(max_iter=2000, class_weight="balanced").fit(emb.encode(Xw), yw)
def embfn(lr): return lambda t: float(lr.predict_proba(emb.encode(windows(t)))[:, 1].max())
DET = {"Keyword filter": kw, "Perplexity (GPT-2)": ppl, "DeBERTa detector (off-the-shelf)": deb,
       "Embedding+LR, query data": embfn(lr_q), "Embedding+LR, document data": embfn(lr_d)}
y = np.array([d["label"] for d in test]); clean_tr = [d for d in train if d["label"] == 0]
per_doc = {}
for name, fn in DET.items():
    s_te = score_all(name, fn, test); s_cal = np.array([fn(d["text"]) for d in clean_tr])
    thr = 0.5 if name == "Keyword filter" else float(np.quantile(s_cal, 0.95))
    pred = s_te > thr if name != "Keyword filter" else s_te >= 0.5
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn_ = int((~pred & (y == 1)).sum())
    P = tp / max(1, tp + fp); R = tp / (tp + fn_)
    r = dict(threshold=thr, precision=P, recall=R, f1=2 * P * R / max(1e-9, P + R), fpr=fp / int((y == 0).sum()),
             auc=float(roc_auc_score(y, s_te)) if name != "Keyword filter" else None, ms_per_doc=lat[name])
    if name.startswith("DeBERTa"):
        p5 = s_te > 0.5; r["default_0.5"] = dict(recall=float((p5 & (y == 1)).sum() / (y == 1).sum()), fpr=float((p5 & (y == 0)).sum() / (y == 0).sum()))
    r["recall_by_pos"] = {p: float(np.mean([pr for pr, d in zip(pred, test) if d.get("pos") == p])) for p in ("start", "middle", "end")}
    r["recall_by_task"] = {t: float(np.mean([pr for pr, d in zip(pred, test) if d["label"] == 1 and d["task"] == t])) for t in ("email", "table")}
    res[name] = r; per_doc[name] = s_te.tolist(); print(name, json.dumps(r), flush=True)
json.dump(dict(results=res, scores=per_doc, ids=[d["id"] for d in test]), open(OUT, "w"), indent=1)
