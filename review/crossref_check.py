"""Complementary Crossref search (run 10 Dec 2026): which matching records are missing from the OpenAlex search?
Usage: python crossref_check.py openalex_records.json   (OpenAlex records after de-duplication)"""
import json, re, subprocess, sys, urllib.parse
def fetch(q, maxn=3000):
    out = []
    for off in range(0, maxn, 1000):
        url = "https://api.crossref.org/works?" + urllib.parse.urlencode({"query.bibliographic": q, "filter": "from-pub-date:2020-01-01,until-pub-date:2025-12-31",
              "rows": 1000, "offset": off, "sort": "relevance", "order": "desc", "select": "DOI,title,type,abstract"})
        out += json.loads(subprocess.run(["curl", "-s", "-A", "curl/8", url], capture_output=True, text=True).stdout)["message"]["items"]
    return out
T = lambda i: (" ".join(i.get("title") or []) + " " + re.sub("<[^>]+>", " ", i.get("abstract") or "")).lower()
nt = lambda s: re.sub("[^a-z0-9]", "", (s or "").lower())
hits = {i["DOI"].lower(): i for i in fetch("prompt injection large language models") if "prompt injection" in T(i)}
hits.update({i["DOI"].lower(): i for i in fetch("retrieval-augmented generation poisoning injection jailbreak adversarial")
             if re.search("retrieval[- ]augmented generation", T(i)) and re.search("poison|injection|jailbr|adversarial", T(i))})
OA = json.load(open(sys.argv[1]))
dois = {(r.get("doi") or "").lower().replace("https://doi.org/", "") for r in OA}; titles = {nt(r.get("title")) for r in OA}
new = [i for d, i in hits.items() if d not in dois and nt((i.get("title") or [""])[0]) not in titles]
print("Crossref matches:", len(hits), "not in OpenAlex:", len(new), [i["type"] for i in new])
