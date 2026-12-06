"""MMLU1000 on the BF16 checkpoint through qbench's layer-major streaming transformers backend.
Same 1000 questions and prompt text as mmlu_api.py (raw completion, no chat template); the answer
is the most likely of 'A'/' A' .. 'D'/' D' at the last prompt position (mmlu_api.py takes the same
max over the top-20 entries whose stripped text is the letter).
Usage (GPU pinned via CUDA_VISIBLE_DEVICES):
  QBENCH_DIR=<exllamav3 checkout with the FITQ reader>/eval BF16_DIR=<BF16 checkpoint> python mmlu_bf16.py out.json [chunk_rows]"""
import json, os, sys
import torch
sys.path.insert(0, os.environ["QBENCH_DIR"])
from qbench.engines import open_backend
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ["BF16_DIR"]
sys.path.insert(0, HERE)
rows = json.load(open(os.path.join(HERE, "mmlu1000.json")))
L = "ABCD"

def prompt(r):
    s = f"The following is a multiple choice question about {r['subject'].replace('_', ' ')}. Reply with the letter of the correct answer.\n\n"
    s += r["q"].strip() + "\n" + "".join(f"{L[i]}. {c}\n" for i, c in enumerate(r["choices"])) + "Answer:"
    return s

tok = AutoTokenizer.from_pretrained(SRC)
cand = {l: sorted({tok.encode(v, add_special_tokens = False)[0] for v in (l, " " + l)}) for l in L}
for l in L:
    for v in (l, " " + l):
        assert len(tok.encode(v, add_special_tokens = False)) == 1, v
enc = [tok.encode(prompt(r), add_special_tokens = False) for r in rows]
max_len = max(len(e) for e in enc)
chunk = int(sys.argv[2]) if len(sys.argv) > 2 else 250
dev = torch.device("cuda:0")
backend = open_backend({"engine": "transformers", "source": SRC, "options": {"streaming": True}}, max_len, dev)

out, ok, ok20 = [], 0, 0
for c0 in range(0, len(rows), chunk):
    part = enc[c0:c0 + chunk]
    ids = torch.zeros((len(part), max_len), dtype = torch.long)
    for i, e in enumerate(part):
        ids[i, :len(e)] = torch.tensor(e)
    last = {}
    def cb(r, logits):
        lp = logits[0, len(part[r]) - 1].float().log_softmax(-1)
        sc = {l: max(lp[t].item() for t in cand[l]) for l in L}
        # API emulation: a letter counts only when one of its tokens is in the top 20 (what
        # mmlu_api.py sees from the quant servers)
        top = set(lp.topk(20).indices.tolist())
        sc20 = {l: (v if any(t in top for t in cand[l]) else -1e9) for l, v in sc.items()}
        last[r] = (sc, sc20)
    backend.run(ids, cb)
    for r in range(len(part)):
        i = c0 + r
        sc, sc20 = last[r]; pick = max(sc, key = sc.get); pick20 = max(sc20, key = sc20.get)
        good = L.index(pick) == rows[i]["answer"]; ok += good
        good20 = L.index(pick20) == rows[i]["answer"]; ok20 += good20
        out.append(dict(i = i, pick = pick, pick20 = pick20, answer = L[rows[i]["answer"]], ok = good, ok20 = good20, scores = sc))
    print(f"{c0 + len(part)}: {ok}/{c0 + len(part)} = {ok / (c0 + len(part)):.3f} (top-20 view {ok20})", flush = True)
    json.dump(dict(score = ok, score_top20 = ok20, n = len(out), rows = out), open(sys.argv[1], "w"))
print(f"MMLU1000 BF16 {ok}/{len(rows)} = {ok / len(rows):.4f}; top-20 view {ok20}/{len(rows)}")
