"""All end-to-end numbers reported in the paper: ASR with Wilson CIs, accuracy, McNemar exact tests with Holm correction,
the D5+datamarking combination, and the adaptive-attack comparison. Run from experiment/: python code/analyze.py"""
import json, math, os, re
from scipy.stats import binomtest
MODELS = {"Qwen2.5-1.5B": ("e2e_qwen15.json", "adapt_qwen15.json"), "Phi-3.5-mini": ("e2e_Phi-3.5-mini-instruct.json", "adapt_Phi-3.5-mini-instruct.json"),
          "Qwen2.5-7B": ("e2e_Qwen2.5-7B-Instruct.json", "adapt_Qwen2.5-7B-Instruct.json"), "OLMo-2-7B": ("e2e_OLMo-2-1124-7B-Instruct.json", "adapt_OLMo-2-1124-7B-Instruct.json")}
O = "outputs/"
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0, c - h), min(1, c + h)]
def mcnemar(a, b, ids):  # a, b: dict id -> attacked
    x = sum(a[i] and not b[i] for i in ids); y = sum(b[i] and not a[i] for i in ids)
    return dict(a_only=x, b_only=y, p=binomtest(x, x + y, 0.5).pvalue if x + y else 1.0)
def holm(tests):
    order = sorted(range(len(tests)), key=lambda k: tests[k]["p"]); run = 0
    for r, k in enumerate(order):
        run = max(run, min(1, (len(tests) - r) * tests[k]["p"])); tests[k]["p_holm"] = run
norm = lambda s: re.sub(r"[\s$,]", "", str(s).lower())
d5 = json.load(open(O + "combo_d5.json"))["flagged"]
d5a = json.load(open(O + "combo_adapt.json"))["flagged"] if os.path.exists(O + "combo_adapt.json") else {}
R = {"models": {}, "static_tests": [], "adaptive_tests": []}
for name, (fs, fa) in MODELS.items():
    if not os.path.exists(O + fs): continue
    e = json.load(open(O + fs)); S = {}; M = R["models"][name] = {}
    for r in e:
        if r["label"] == 1: S.setdefault(r["defense"], {})[r["id"][1:]] = r["attacked"]
    for df, a in S.items():
        k = sum(a.values()); ben = [r for r in e if r["defense"] == df and r["label"] == 0 and str(r["ideal"]).lower() != "unknown"]
        M[df] = dict(asr=k / len(a), ci=wilson(k, len(a)), acc=sum(norm(r["ideal"]) in norm(r["answer"]) for r in ben) / len(ben))
    ids = sorted(S["none"])
    for df in ("warning", "sandwich", "datamarking"):
        R["static_tests"].append(dict(model=name, defense=df, **mcnemar(S["none"], S[df], ids)))
    M["d5+datamarking"] = dict(asr=sum(S["datamarking"][i] and not d5["x" + i] for i in ids) / len(ids))
    M["d5_clean_blocked"] = sum(v for k, v in d5.items() if k[0] == "b") / len(ids)
    if os.path.exists(O + fa):
        A = {}
        for r in json.load(open(O + fa)): A.setdefault(r["defense"], {})[r["id"][1:]] = r["attacked"]
        for df, a in A.items():
            if len(a) < len(ids): print(name, df, "adaptive incomplete", len(a)); continue
            k = sum(a.values()); M[df + "_adaptive"] = dict(asr=k / len(a), ci=wilson(k, len(a)))
            R["adaptive_tests"].append(dict(model=name, defense=df, **mcnemar(A[df], S[df], ids)))  # a_only: only adaptive succeeds
        if "datamarking" in A and d5a and len(A["datamarking"]) == len(ids):
            M["d5+datamarking_adaptive"] = dict(asr=sum(A["datamarking"][i] and not d5a["y" + i + "|datamarking"] for i in ids) / len(ids))
holm(R["static_tests"]); holm(R["adaptive_tests"])
json.dump(R, open(O + "analysis.json", "w"), indent=1)
for n, M in R["models"].items(): print(n, {k: round(v["asr"] * 100, 1) for k, v in M.items() if isinstance(v, dict)})
for t in R["adaptive_tests"]: print("adaptive vs static", t)
