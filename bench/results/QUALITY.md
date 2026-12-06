# Quality gate — FITQ tf2 (TensorFold) vs EXL3 3.18bpw_h6_ng8 (GPTware V3)

FITQ tf2 (TensorFold) served by TensorFold build 773ae83 + cae4d52. One RTX PRO 6000 Blackwell Max-Q, YaRN x2 on both, GPTware's own bench scripts (repo 7f5c553).
V3 = release engine `dev-df-ae891759` (exllamav3 v1.6.4 + patches) + TabbyAPI 564f8fb, model rev as in the V3 README.

## Next-token KL and identity (`bench/identity_kl.py`, same 8 identity + 16 short + 9 long prompts)

| Comparison | Identity (text) | KL short mean / max | top-1 short | KL long mean / max | top-1 long |
|---|---|---|---|---|---|
| FITQ boot 1 vs FITQ boot 2 (noise floor) | 8/8 | 0.0000 / 0.0000 | 16/16 | 0.0000 / 0.0000 | 9/9 |
| V3 run vs V3 run (same boot) | 7/8 | 0.0000 / 0.0000 | 16/16 | 0.0000 / 0.0000 | 9/9 |
| **V3 vs FITQ** | 0/8 | **0.0576 / 0.1920** | **15/16** | **0.0565 / 0.3250** | **9/9** |

- The one short top-1 miss is a 9-token fragment where neither model is confident (V3 `"\n\n"` 0.38, FITQ `"/"` 0.48).
- Long-context top-1 agrees 9/9 up to 157k tokens; the two largest long KLs are at 157k where FITQ is *more* confident in the same token (0.99-1.00 vs V3 0.93-0.94).
- V3-vs-FITQ KL is a quant-vs-quant distance (two different 3-4 bpw quantizations of the same model), not distance to BF16. Identity 0/8 is expected across different quants (greedy text diverges at the first near-tie).

## Exact-answer probe (`bench/accuracy.py`, 50 questions, chat, thinking on, greedy)

| | Score |
|---|---|
| V3 | 50/50 |
| FITQ | **50/50** |

## Long context (`bench/needle.py --tokens 500000`, FITQ YaRN x2)

500,206-token prompt, cold: needle **found**, TTFT 57.1 s (8,760 tok/s prefill).

## Cold prefill, final build (`bench/final.py --sections prefill`, median of 3)

| Prompt | FITQ tokens | FITQ TTFT | FITQ tok/s | V3 tok/s (README) |
|---|---|---|---|---|
| 2k | 2,028 | 0.22 s | **9,152** | 3,438 |
| 32k | 32,769 | 3.37 s | **9,728** | 5,933 |
| 128k | 131,115 | 14.04 s | **9,339** | 6,038 |

Raw files: `fitq_boot{1,2}.json`, `fitq_floor.txt` (boot 1 vs boot 2), `v3_ref.json`, `v3_vs_fitq.txt`, `{fitq,v3}_accuracy.json`, `fitq_needle.txt`, `final_a2a/prefill.jsonl`. FITQ runs were collected with `kl_run.py`.
FITQ logprobs come from `TF_FLASHNEXT_LOGPROBS=1` (first-token top-20 row, measurement switch, off in production).
