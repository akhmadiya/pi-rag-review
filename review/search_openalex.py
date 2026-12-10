import json, sys, urllib.parse, urllib.request, time
def get(u):
    for i in range(4):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":"curl/8"}),timeout=90))
        except urllib.error.HTTPError as e:
            print("ERR", e.code, e.read()[:200]); time.sleep(3)
    raise SystemExit(1)
def oa(flt, out):
    page=1; res=[]
    while True:
        d=get("https://api.openalex.org/works?"+urllib.parse.urlencode({"filter":flt,"per-page":100,"page":page}))
        if not d["results"]: break
        res+=d["results"]; page+=1
        if len(res)>=d["meta"]["count"]: break
    json.dump(res,open(out,"w")); print(out, d["meta"]["count"], len(res))
oa(sys.argv[1], sys.argv[2])
