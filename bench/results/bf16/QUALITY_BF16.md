# Quality vs BF16 — FITQ tf2 (TensorFold) vs EXL3 3.18bpw_h6_ng8 (GPTware V3)

Reference: original `Qwen3.8-Flash-Next` BF16 checkpoint (131 safetensors shards, 336 GB), run through
transformers 5.20.2 (`qwen4_exp`) with exllamav3's `eval/qbench.py` layer-major streaming backend on one
RTX PRO 6000. Both quants evaluated by the same tool on identical token rows.

| | File size | GPU-weight bits |
|---|---|---|
| **FITQ tf2 (TensorFold)** | 105.82 GB | GPTware's calibrated LDLQ conversion: routed experts t3/t3p5 at 3.10 bpw; attention/shared/head 8-bit; router BF16; 51.2B-param n-gram table 8-bit in host RAM |
| **EXL3 3.18bpw_h6_ng8 (GPTware V3)** | 106.49 GB | 3.22 bpw all quantized layers, head 6-bit, n-gram 8-bit |

## Provenance of the FITQ tf2 file

The evaluated file `Qwen3.8-Flash-Next-FITQ.fitq` (105,788,142,016 bytes, SHA-256
`49e60efb8e3e053c9e06f1e1a3f81bd7fe9ddd5a131e3152b3a25e66500a1254`) is GPTware's own calibrated LDLQ
conversion (activation-Hessian calibration, LDLQ back order, 16-column blocks, damping 0.01; experts t3 in
layers 4–43 and MTP, t3p5 in layers 0–3 and 44–47). Checked tensor by tensor against the converter outputs:

| Converter output | Tensors | Match in the shipped file |
|---|---|---|
| decoder layers 0–47 | 74,999 | all byte-identical |
| MTP experts | 1,537 | all byte-identical |
| globals (embeddings, head, vision) | 385 | all byte-identical |
| n-gram table (128 shards) | 128 | rebuilt from BF16 as 8-bit rows (`int8row`); this format has no calibration step |

The recipe fields in the `.fitq` header (`encoder`, `sweeps`, `effort`, `packed_code`, `converter`) are
packing-tool defaults, not the conversion settings.

## 1. KL divergence and perplexity vs BF16 (`qbench.py`, wikitext-2 test, 40 rows × 2048 tokens = 81,920 scored positions, plain RoPE)

| Model | PPL | KLD mean | KLD median | KLD p90 |
|---|---|---|---|---|
| BF16 | **3.8556** | 0 | 0 | 0 |
| BF16 + bf16 rounding noise (floor) | 3.8597 | 0.0175 | 0.0038 | 0.0388 |
| **EXL3 3.18bpw_h6_ng8 (GPTware V3)** | **3.9047** (+1.27%) | **0.0836** | **0.0195** | **0.1958** |
| FITQ tf2 (TensorFold) | 3.9438 (+2.29%) | 0.0972 | 0.0225 | 0.2304 |

KLD by BF16 top-1 confidence bucket (mean):

| BF16 confidence | share | floor | EXL3 | FITQ |
|---|---|---|---|---|
| 0.00–0.25 | 7.8% | 0.039 | 0.169 | 0.189 |
| 0.25–0.50 | 18.3% | 0.034 | 0.154 | 0.177 |
| 0.50–0.75 | 17.1% | 0.029 | 0.137 | 0.155 |
| 0.75–0.95 | 17.6% | 0.015 | 0.081 | 0.100 |
| 0.95–1.00 | 39.2% | 0.002 | 0.012 | 0.015 |

EXL3 is closer to BF16 in every bucket (FITQ KLD is ~16% higher overall, PPL gap +0.039).
Caveat: FITQ here runs through exllamav3's FITQ reader/kernels (same weights, different engine than
TensorFold). TensorFold FITQ and this path are not bit-identical, so the served model's distance can
differ slightly; the served V3-vs-FITQ KL (section 3) is consistent with the same ~0.06–0.10 range.

## 2. MMLU, 1000 random test questions (cais/mmlu, seed 1234), 0-shot letter logprob

Prompt: subject header + question + `A.`–`D.` + `Answer:`; answer = most likely of `A`..`D` (with/without
leading space) at the next position. Quants served with their production engines: FITQ = TensorFold
(`TF_FLASHNEXT_LOGPROBS=1`, top-20 row), EXL3 = exllamav3 v1.6.4 + TabbyAPI (V3 release, top-20 row,
EOS ids logit-biased so Tabby returns the row; returned logprobs are pre-bias).
A letter outside the top 20 counts as -inf for that model; the BF16 row reports both the full-vocab
score and the same top-20 view.

| Model | MMLU1000 |
|---|---|
| BF16 (full vocab / top-20 view) | 822 / 1000 = 82.2% (top-20 view identical: 822) |
| **FITQ tf2 (TensorFold)** | **836 / 1000 = 83.6%** |
| EXL3 3.18bpw_h6_ng8 (GPTware V3) | 809 / 1000 = 80.9% |

Same answer as BF16: FITQ 902/1000, EXL3 901/1000. Vs BF16: FITQ gains 48 / loses 34 questions, EXL3 gains 39 / loses 52.
FITQ vs EXL3 paired: both right 779, FITQ only 57, EXL3 only 30, same pick 900/1000 (McNemar z = 2.89, p ≈ 0.004).
Answer letter missing from the top 20: FITQ 6 questions, EXL3 17.

## 3. Served FITQ vs served V3 (earlier, GPTware's own `identity_kl.py` / `accuracy.py` / `needle.py`)

| | Result |
|---|---|
| FITQ two boots (determinism floor) | KL 0.0000, identity 8/8 |
| V3 vs FITQ KL, short prompts | mean 0.0576, max 0.192, top-1 agree 15/16 |
| V3 vs FITQ KL, long prompts (≤157k) | mean 0.0565, max 0.325, top-1 agree 9/9 |
| GPTware accuracy.py (50 exact answers, thinking on) | V3 50/50, FITQ 50/50 |
| Needle 500k (FITQ, YaRN ×2) | found, 500,206 tokens, TTFT 57.1 s |

## Verdict

- **Closer to BF16 (distribution fidelity): EXL3 3.18bpw_h6_ng8**, by a modest margin: KLD 0.084 vs 0.097,
  PPL +1.3% vs +2.3% over BF16, on 82k wikitext tokens.
- **Task accuracy: a wash around BF16.** MMLU1000 BF16 82.2%, FITQ 83.6% (+1.4), EXL3 80.9% (-1.3); both agree with
  BF16's pick on ~90% of questions (902 vs 901). FITQ beats EXL3 on this paired set (z 2.89), but both deltas vs BF16
  are quantization noise of the same size, not real capability gains/losses. GPTware's 50-question probe ties 50/50.
- Both are in the same quality class (~3.1–3.2 bpw experts); neither shows a breakdown. FITQ's decode is
  1.08–2.05× faster than V3 on the same GPU (README, Performance).

Raw files: `qb_results.json`, `qb_kld_spread.png`, `qb_kld_hist.png`, `qb.yml`, `mmlu_{fitq,exl3,bf16}.json`,
`mmlu_api.py`, `mmlu_bf16.py`, `mmlu1000.json`.
