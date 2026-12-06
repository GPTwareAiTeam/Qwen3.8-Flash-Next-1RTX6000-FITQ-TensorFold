"""identity_kl.py's run(), split: identity as greedy text (no logprobs), KL prompts with top-20 first-token rows.
Same prompts (common.py), same record format, so identity_kl.py compare reads the output.
Usage: GPTWARE_BENCH=<GPTware repo>/bench python kl_run.py out.json [--short-only]
(common.py's post() reads the server address from GPTware's own settings.)"""
import json, os, sys
sys.path.insert(0, os.environ["GPTWARE_BENCH"])
from common import IDENTITY, long_kl_prompts, post, short_kl_prompts
out, short_only = sys.argv[1], len(sys.argv) > 2 and sys.argv[2] == '--short-only'
res = {"identity_text": [], "identity_tokens": [], "kl": []}
for p in IDENTITY:
    _, d = post({"prompt": p, "max_tokens": 128, "loop_detect_window": 0})
    res["identity_text"].append(d["choices"][0]["text"]); res["identity_tokens"].append([])
prompts = [("short", p) for p in short_kl_prompts()] + ([] if short_only else [("long", p) for p in long_kl_prompts()])
for kind, p in prompts:
    _, d = post({"prompt": p, "max_tokens": 1, "logprobs": 20, "top_logprobs": 20, "loop_detect_window": 0})
    lp = d["choices"][0].get("logprobs") or {}
    res["kl"].append(dict(kind=kind, ptok=d["usage"]["prompt_tokens"], top=(lp.get("top_logprobs") or [None])[0]))
    print(f"{kind} {d['usage']['prompt_tokens']} tokens", file=sys.stderr, flush=True)
json.dump(res, open(out, "w")); print(f"wrote {out}")
