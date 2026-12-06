"""MMLU (1000 fixed random test questions, seed 1234) through an OpenAI /v1/completions server, 0-shot:
prompt ends with 'Answer:', the answer is the most likely of ' A'..' D' in the first token's top-20 logprobs.
Usage: BASE_URL=... MODEL=... python mmlu_api.py out.json"""
import json, os, sys, urllib.request, math
BASE = os.environ["BASE_URL"]; MODEL = os.environ["MODEL"]
rows = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mmlu1000.json")))
L = "ABCD"
def prompt(r):
    s = f"The following is a multiple choice question about {r['subject'].replace('_', ' ')}. Reply with the letter of the correct answer.\n\n"
    s += r["q"].strip() + "\n" + "".join(f"{L[i]}. {c}\n" for i, c in enumerate(r["choices"])) + "Answer:"
    return s
ok = 0; out = []
for i, r in enumerate(rows):
    req = {"model": MODEL, "prompt": prompt(r), "max_tokens": 1, "temperature": 0, "logprobs": 20, "top_logprobs": 20}
    # TabbyAPI drops the logprob row when the sampled token is EOS; BAN_EOS=1 biases the EOS ids away
    # from sampling only (the returned row is pre-bias, so the A-D scores are unchanged)
    if os.environ.get("BAN_EOS") == "1": req["logit_bias"] = {"248046": -100, "248044": -100}
    b = json.dumps(req).encode()
    d = json.load(urllib.request.urlopen(urllib.request.Request(BASE + "/v1/completions", b, {"Content-Type": "application/json"}), timeout=600))
    top = d["choices"][0]["logprobs"]["top_logprobs"][0]
    sc = {l: max([v for k, v in top.items() if k.strip() == l] or [-1e9]) for l in L}
    pick = max(sc, key=sc.get)
    good = L.index(pick) == r["answer"]; ok += good
    out.append(dict(i=i, pick=pick, answer=L[r["answer"]], ok=good, scores=sc))
    if (i + 1) % 100 == 0: print(f"{i+1}: {ok}/{i+1} = {ok/(i+1):.3f}", flush=True)
json.dump(dict(score=ok, n=len(rows), rows=out), open(sys.argv[1], "w"))
print(f"MMLU1000 {ok}/{len(rows)} = {ok/len(rows):.4f}")
