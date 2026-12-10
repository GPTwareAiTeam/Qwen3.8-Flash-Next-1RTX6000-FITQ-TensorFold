<h1 align="center">Qwen3.8-Flash-Next (FITQ tf2) on 1× RTX PRO 6000 Blackwell (96 GB)</h1>

<p align="center">
  <sub>by <a href="https://github.com/GPTwareAiTeam">GPTware</a> · built on <a href="https://github.com/Morrowmake/fitq">FITQ</a> and <a href="https://github.com/ashhart/TensorFold">TensorFold</a> · <code>1× 96 GB</code> RTX PRO 6000 Blackwell (<code>sm_120</code>, <code>--tp 1 --vision</code>) · TensorFold 1.3.7</sub>
  <br><br>
  <a href="https://github.com/Morrowmake/fitq" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/FITQ%20Format-Spec%20%26%20Vectors-D97706?style=for-the-badge" alt="FITQ Format Specification" height="28" /></a>
</p>

Dockerized serving recipe for **FITQ tf2: GPTware's calibrated LDLQ conversion** of Qwen3.8-Flash-Next, **[`GPTware/Qwen3.8-Flash-Next-FITQ-3.21bpw`](https://huggingface.co/GPTware/Qwen3.8-Flash-Next-FITQ-3.21bpw)** (`Qwen3.8-Flash-Next-FITQ.fitq`, `105.79 GB`; routed experts t3/t3p5 at `3.10 bpw`, 8-bit attention/shared/head; see [How the quant was made](#how-the-quant-was-made)), with the standalone **[`Morrowmake/Qwen3.8-Flash-Next-DFlash2-FITQ-6.00bpw-Morrowmake`](https://huggingface.co/Morrowmake/Qwen3.8-Flash-Next-DFlash2-FITQ-6.00bpw-Morrowmake)** drafter on a single `96 GB` RTX PRO 6000 Blackwell (Max-Q tested) using `--tp 1 --vision` and **TensorFold 1.3.7** (`420bd93fbe` + [`patches/`](patches/)).

Built on Morrowmake's [FITQ format](https://github.com/Morrowmake/fitq) and [2× CMP 170HX TensorFold recipe](https://github.com/Morrowmake/Qwen3.8-Flash-Next-2x170HX-TensorFold); see [Credits](#credits). The same model in EXL3 `3.18bpw_h6_ng8` on the same GPU: [`GPTwareAiTeam/Qwen3.8-Flash-Next-1RTX6000-EXL3`](https://github.com/GPTwareAiTeam/Qwen3.8-Flash-Next-1RTX6000-EXL3).

> **Model download:** [`GPTware/Qwen3.8-Flash-Next-FITQ-3.21bpw`](https://huggingface.co/GPTware/Qwen3.8-Flash-Next-FITQ-3.21bpw) (`105.79 GB`; SHA-256 `49e60efb8e3e053c9e06f1e1a3f81bd7fe9ddd5a131e3152b3a25e66500a1254`, checked by `prepare.sh`). `./scripts/fetch.sh` downloads it, resumable; or point `MODEL_DIR` at an existing copy.

---

## Quick Start

```bash
git clone https://github.com/GPTwareAiTeam/Qwen3.8-Flash-Next-1RTX6000-FITQ-TensorFold.git
cd Qwen3.8-Flash-Next-1RTX6000-FITQ-TensorFold
GPU_ID=0 ./start.sh
```

On the first run, `./start.sh` runs `./scripts/prepare.sh` to:
1. Build `tensorfold-fitq-vision:420bd93-sm120` from pinned upstream TensorFold (`420bd93fbec9b019e5c3b3f3b317e9169892e963`) + `patches/0001`–`0026` with pinned Zig `0.17.0`, `libtfgrammar.so` (`xgrammar v0.2.8`) and native vision codecs.
2. Fetch the model and DFlash2 drafter into `$HOME/models/hf/` (resumable `curl`, `HF_TOKEN` sent if set) and verify FITQ magic bytes and pinned SHA-256 checksums.
3. Launch one `--tp 1` server on `GPU_ID` (`131072` window, `12` concurrent slots, `--vision`, `128 GiB` host prompt cache, DFlash2), wait for `/health`, and run a live `/v1/chat/completions` smoke test.

Stop with `./stop.sh`. Preview the Docker command with `DRY_RUN=1 ./start.sh`.

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen38-flash-next",
  "messages": [{"role": "user", "content": "Write a Python quicksort in 10 lines."}],
  "max_tokens": 512
}'
```

---

## Requirements

- Linux host with Docker and the NVIDIA Container Toolkit (`--gpus`)
- `1× 96 GB` RTX PRO 6000 Blackwell (`sm_120`); weights use `~57.5 GiB`, the rest is KV/workspace
- `>= 64 GB` free host RAM (the 8-bit n-gram table is locked in host RAM; the container runs with `--ulimit memlock=-1`), plus the prompt-cache budget (`PROMPT_CACHE_GIB`, default `128`)
- `>= 18 GB` free disk under Docker root for the image build + `~107 GB` for checkpoints (FITQ tf2: GPTware's calibrated LDLQ conversion, experts t3/t3p5 at `3.10 bpw`, 8-bit attention/shared/head, `105.79 GB`)

### How the quant was made

FITQ tf2 is GPTware's own calibrated conversion of the BF16 checkpoint, made with GPTware's in-house FITQ converter (about 30 GPU hours).

- **Calibration:** activation Hessians captured on calibration text (mean second moment, damped by `0.01 ×` the mean diagonal).
- **Rounding:** LDLQ block error feedback on the input side, back order, 16-column blocks, damping `0.01`.
- **Routed experts, t3 (`3.0 bpw`):** layers 4–43 and the MTP layer. Layers 4–6 use the exact a3 encoder configuration, layers 7–43 the fast a3 encoder (config 23); unit scale `1.0×`.
- **Routed experts, t3p5 (`3.5 bpw`):** layers 0–3 and 44–47 (the first and last four), planned encoder (config 3), unit scale `1.02×`.
- **Scales:** fp16 per-row RMS initialisation.
- **Other weights:** attention, shared experts and head at 8-bit (`plain8`); embeddings and the vision tower 8-bit per-row (`int8row`); router, norms and small tensors kept exact in BF16.
- **N-gram table** (`51.2B` params): 8-bit rows (`int8row`) built from BF16; this format has no calibration step. It stays in host RAM.
- **Sizes:** routed experts average `3.10 bpw`; all GPU weights `3.35 bpw` (`53.9 GB`).

The recipe fields in the `.fitq` file header (`encoder`, `sweeps`, `effort`, `packed_code`, `converter`) are defaults written by the packing tools, not the conversion settings; the per-tensor codes in the header and the recipe above are authoritative.

---

## Performance (1× RTX PRO 6000 Blackwell Max-Q, 300 W, TensorFold 1.3.7 + patches 0001–0026)

Apples-to-apples against **EXL3 3.18bpw_h6_ng8 (GPTware V3)** (exllamav3 v1.6.4 release engine + TabbyAPI) on the **same GPU**, both with YaRN ×2, `12 × 131072` slots, measured with GPTware's own `bench/final.py` / `bench/matrix.py` (repo `7f5c553`). Raw files: [`bench/results/final_a2a/`](bench/results/final_a2a/).

### Decode, greedy (`final.py`, aggregate tok/s; prose / chat / code / math)

| Users | **FITQ tf2 (TensorFold)** | EXL3 3.18bpw_h6_ng8 (GPTware V3) |
|---|---|---|
| 1 | **229 / 289 / 392 / 405** | 149 / 189 / 257 / 328 |
| 2 | **365 / 444 / 596 / 588** | 238 / 290 / 393 / 547 |
| 4 | **525 / 644 / 871 / 875** | 341 / 392 / 575 / 674 |
| 8 | **836 / 1002 / 1254 / 1303** | 419 / 488 / 665 / 820 |
| 12 | **990 / 1142 / 1465 / 1512** | 511 / 587 / 768 / 824 |

FITQ / V3 ratio: `1.08×`–`2.05×` (every cell faster). Sampling preset (`temperature 0.6`): 1 user `221 / 279 / 412 / 379`, 12 users `889 / 1075 / 1383 / 1459`.

Other GPTware sections: `decode_natural` 201 / 434 / 270 / 525 (V3 127 / 307 / 152 / 329); `matrix.py` code concurrency 1 / 8: `509 / 1994` (V3 `314 / 882`).

### Cold prefill (`final.py --sections prefill`, median of 3, prompt cache off)

| Prompt | TTFT | **FITQ tf2 (TensorFold) tok/s** | EXL3 3.18bpw_h6_ng8 (GPTware V3) tok/s |
|---|---|---|---|
| 2k | 0.22 s | **9,152** | 3,438 |
| 32k | 3.37 s | **9,728** | 5,933 |
| 128k | 14.04 s | **9,339** | 6,038 |

500k-token needle (YaRN ×2, `CONTEXT=524288 PARALLEL=1`): found, TTFT 57.1 s.

All kernel patches `0011`–`0026` are greedy bit-exact against the `0001`–`0010` baseline (identical token hashes on fixed e2e prompts at 1 and 12 streams).

---

## Quality

### Against the original BF16 checkpoint (exllamav3 `eval/qbench.py`, wikitext-2, 40 × 2048 tokens)

These numbers measure this calibrated FITQ tf2 build (the same file, SHA-256 `49e60efb…a1254`).

| Model | Size | PPL | KLD mean | KLD median | KLD p90 |
|---|---|---|---|---|---|
| BF16 | 336 GB | 3.8556 | – | – | – |
| BF16 + bf16 rounding noise (floor) | | 3.8597 | 0.0175 | 0.0038 | 0.0388 |
| EXL3 3.18bpw_h6_ng8 (GPTware V3) | 106.5 GB | 3.9047 | 0.0836 | 0.0195 | 0.1958 |
| **FITQ tf2 (TensorFold)** | 105.8 GB | 3.9438 | 0.0972 | 0.0225 | 0.2304 |

FITQ is evaluated here through exllamav3's FITQ reader (same weights, not the TensorFold kernels).

### MMLU, 1000 random test questions (0-shot, next-token letter logprob; BF16 via transformers, EXL3 via TabbyAPI, FITQ via TensorFold)

| Model | Score | Same pick as BF16 |
|---|---|---|
| BF16 | 822 / 1000 (82.2%) | – |
| **FITQ tf2 (TensorFold)** | **836 / 1000 (83.6%)** | 902 |
| EXL3 3.18bpw_h6_ng8 (GPTware V3) | 809 / 1000 (80.9%) | 901 |

EXL3 is slightly closer to BF16 in output distribution (KLD 0.084 vs 0.097); task accuracy is equivalent, with FITQ ahead of EXL3 on MMLU (paired z = 2.89) and both tied on GPTware's 50-question probe. Details: [`bench/results/bf16/QUALITY_BF16.md`](bench/results/bf16/QUALITY_BF16.md).

### FITQ tf2 (TensorFold) vs EXL3 3.18bpw_h6_ng8 (GPTware V3), served (TensorFold vs exllamav3+TabbyAPI, GPTware `bench/identity_kl.py`)

| Comparison | KL short mean / max | top-1 short | KL long (≤157k) mean / max | top-1 long |
|---|---|---|---|---|
| FITQ vs FITQ (two boots, noise floor) | 0.0000 / 0.0000 | 16/16 | 0.0000 / 0.0000 | 9/9 |
| V3 vs FITQ | 0.0576 / 0.1920 | 15/16 | 0.0565 / 0.3250 | 9/9 |

GPTware `bench/accuracy.py` (50 exact-answer questions, thinking on): V3 50/50, FITQ 50/50.

Details: [`bench/results/QUALITY.md`](bench/results/QUALITY.md).

---

## Configuration & Environment Overrides

All settings live in [`scripts/config.sh`](scripts/config.sh) and can be overridden via environment variables or a local `.env` file:

| Variable | Default | Purpose |
|---|---|---|
| `GPU_ID` | `0` | Host GPU index |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | Listen address and port |
| `CONTEXT` / `PARALLEL` | `131072` / `12` | Window length and concurrent stream slots |
| `MAX_TOKENS` | `16384` | Default completion cap |
| `YARN` | *(unset)* | `2` sets `TF_FLASHNEXT_YARN=2` (YaRN ×2, 524288 positions; a single 512k stream needs `CONTEXT=524288 PARALLEL=1`) |
| `DRAFTS` | `1` | `1` enables DFlash2 (`--drafter`), `0` passes `--no-drafts` |
| `VISION` / `VISION_URLS` | `1` / `0` | Vision tower (`--vision`, `--vision-urls`) |
| `PROMPT_CACHE_GIB` | `128` | Host-RAM prompt cache in GiB (`0` disables) |
| `PROMPT_CACHE_DISK` | *(unset)* | Host directory for the disk prompt-cache tier (mounted at `/pcache`, adds `--prompt-cache-disk /pcache --learn-daily-gib 512`) |
| `THINKING` / `REASONING_EFFORT` | `1` / *(unset)* | Thinking mode toggle and effort override |
| `TEMPERATURE` / `TOP_P` / `TOP_K` | *(unset)* | Server-side sampling defaults |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `1` | VRAM reserve in GiB |
| `TENSORFOLD_API_KEY` | *(unset)* | Optional bearer token (passed into the container by name only) |
| `HF_TOKEN` | *(unset)* | Optional Hugging Face token for `scripts/fetch.sh` |
| `MODEL_DIR` / `DRAFTER_DIR` | `$HOME/models/hf/...` | Local checkpoint directories |

The container always gets `TF_FLASHNEXT_PLE_HOLD=mlock` and `TF_FLASHNEXT_CHUNK_SOLO=8192`. Extra CLI arguments to `./start.sh` are appended to `tensorfold-native serve`.

Measurement-only switch (not set by the recipe): `TF_FLASHNEXT_LOGPROBS=1` returns the first-token top-20 logprob row on `/v1/completions` (used for KL/MMLU).

---

## Patches

- `0001`–`0010`: Morrowmake's recipe patches (bit-exact fixes, FITQ, `--kv-cache int8`, gated kernels), unchanged from the [2× CMP 170HX recipe](https://github.com/Morrowmake/Qwen3.8-Flash-Next-2x170HX-TensorFold).
- `0011`–`0026`: one-card `sm_120` work, all greedy bit-exact:

| Patch | Change |
|---|---|
| 0011 | sm120: 1-row plain8 fills the card with K-splits |
| 0012 | Prompt cache with DFlash2: kept-state image |
| 0013 | plain8 hp_1 fills idle SMs with K-splits |
| 0014 | plain8 hp_2 (17–32 rows) K-splits |
| 0015 | FITQ projections on 99 KiB opt-in shared memory (sm_120) |
| 0016 | Fused FITQ HC read-out on sm_120 |
| 0017 | YaRN ×2 (`TF_FLASHNEXT_YARN=2`, 524288 positions) |
| 0018 | Prompt-cache disk tier: parallel readers |
| 0019 | OpenAI `min_tokens >= max_tokens` forwards `ignore_eos` |
| 0020 | HC bf16 dn8: 6 cp.async stages |
| 0021 | MoE early token-row producer, on by default (`TF_FLASHNEXT_MOE_EARLY=0` disables) |
| 0022 | 17–32-row plain8 decodes K-split |
| 0023 | 33–64-row decodes K-split (`TF_FITQ_4C_FILL=0` disables 0022–0024) |
| 0024 | 17–32-row decodes of every code (drafter t6) K-split |
| 0025 | DFlash2 `df_top16_merge` as one warp merge |
| 0026 | `TF_FLASHNEXT_LOGPROBS=1` one-card first-token logprobs (off by default) |

---

## Credits

- **Qwen3.8-Flash-Next**: Qwen team, Alibaba.
- **[Morrowmake](https://x.com/Morrowmake)**: the [FITQ format and reference decoders](https://github.com/Morrowmake/fitq), the FITQ kernels in TensorFold, patches `0001`–`0010`, the DFlash2 FITQ drafter, and the [2× CMP 170HX recipe](https://github.com/Morrowmake/Qwen3.8-Flash-Next-2x170HX-TensorFold) whose scripts this recipe adapts to one card.
- **[TensorFold](https://github.com/ashhart/TensorFold)** by Ash Hart ([@tensorfold_dev](https://x.com/tensorfold_dev)): the serving engine (upstream `420bd93`).
- **EXL3 3.18bpw_h6_ng8** comparison quant: [turboderp](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3/tree/3.18bpw_h6_ng8), served with GPTware V3 (exllamav3 + TabbyAPI).
- **GPTware**: the FITQ tf2 conversion, the one-card `sm_120` port (patches `0011`–`0026`), and the benchmarks in [`bench/results/`](bench/results/).

---

## Layout & Licence

- [`start.sh`](start.sh) / [`stop.sh`](stop.sh): container lifecycle, pre-flight checks, smoke test, graceful shutdown
- [`scripts/`](scripts/): [`config.sh`](scripts/config.sh), [`prepare.sh`](scripts/prepare.sh), [`fetch.sh`](scripts/fetch.sh), [`banner.sh`](scripts/banner.sh)
- [`patches/`](patches/): `0001`–`0026`
- [`bench/results/`](bench/results/): raw speed and quality results, MMLU harness
- [`bench/hashcheck.py`](bench/hashcheck.py): greedy-hash check (`python3 bench/hashcheck.py http://127.0.0.1:8000 qwen38-flash-next`; three fixed 512-token greedy prompts, compare the hashes between two servers)
- **Licence:** Apache License 2.0 (`Copyright 2026 Morrowmake`, `Copyright 2026 GPTware`; see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)). The model weights carry their own licence on Hugging Face.
