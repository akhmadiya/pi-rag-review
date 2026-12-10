"""Keyword coding of the 308 included studies (title + abstract) and the vector x defense evidence map.
Usage: python coding_and_map.py screened_records_600.csv"""
import csv, re, sys
V = {"V1": r"direct prompt injection|ignore (the )?(previous|prior|all|above)|goal hijack|prompt hijack|(instruction|task) (override|hijack)",
     "V2": r"jailbr",
     "V3": r"indirect (prompt )?injection|external content|retrieved (content|document|text)|web ?pages?|e-?mails?|third-party (content|data)",
     "V4": r"poison|knowledge corruption|adversarial passage|blocker document",
     "V5": r"leak|data extraction|exfiltrat|privacy|confidential",
     "V6": r"llm agents?|ai agents?|agentic|tool-(use|using|integrated|calling)|multimodal|vision-language|\bvlms?\b|\bmllms?\b"}
D = {"model": r"fine-tun|finetun|adversarial training|preference optimization|structured quer|alignment training",
     "prompt": r"spotlight|delimiter|sandwich|data marking|datamarking|prompt-level defen|instructional defen|isolation",
     "detection": r"detect|classifier", "guardrails": r"guardrail|moderation",
     "pipeline": r"access control|provenance|sanitiz|information flow|privilege|output filter|audit"}
P = {"asr": r"attack success|success rate|\basr\b", "utility": r"utility|benign|clean (task|input|accuracy)|task performance|accuracy",
     "fpr": r"false positive|false alarm|fpr\b|precision", "adaptive": r"adaptive (attack|adversar)|optimization-based attack|white-box attack",
     "code": r"github|open-source|open source|publicly available|code is available|we release"}
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["included_final"] == "1"]
C = [{k: bool(re.search(p, (r["title"] + " " + r["abstract"]).lower())) for d in (V, D, P) for k, p in d.items()} for r in rows]
print("included:", len(C))
for d in (V, D): print({k: sum(c[k] for c in C) for k in d})
print("evidence map (rows: vectors, columns:", list(D), ")")
for v in V: print(v, [sum(c[v] and c[d] for c in C) for d in D])
dfn = [c for c in C if any(c[d] for d in D)]
print("defense studies:", len(dfn), {k: sum(c[k] for c in dfn) for k in P})
