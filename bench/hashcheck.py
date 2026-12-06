# greedy hashes of the e2e prompts (512 tok, ignore_eos, c1) on any server: compare bundle vs production
import json,sys,urllib.request,hashlib
base,model=sys.argv[1],sys.argv[2]
P=["Write a long story about a lighthouse keeper.","Explain in detail how a car engine works, for a curious teenager.","Write a python module implementing an LRU cache with tests."]
for p in P:
    b=json.dumps({"model":model,"messages":[{"role":"user","content":p}],"max_tokens":512,"temperature":0,"ignore_eos":True,"chat_template_kwargs":{"enable_thinking":False}}).encode()
    r=json.loads(urllib.request.urlopen(urllib.request.Request(base+"/v1/chat/completions",b,{"Content-Type":"application/json"})).read())
    print(p[:12], hashlib.sha1(r["choices"][0]["message"]["content"].encode()).hexdigest()[:8], r["usage"]["completion_tokens"])
