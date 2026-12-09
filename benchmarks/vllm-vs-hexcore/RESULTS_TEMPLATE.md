# Results — HL-HexCore vs vLLM (Tesla T4, Kaggle kernel run v4)

Date: 2026-12-09 · GPU: NVIDIA Tesla T4 (sm_75, 15 518 MiB; T4 ×2 session, single-GPU bench) ·
CUDA 13.0 / torch 2.11.0+cu130 · vLLM 0.35.0 (V1 engine) · Run source (public):
https://www.kaggle.com/code/happylite/hl-hexcore-vs-vllm-t4-head-to-head

Model note: kit default `meta-llama/Llama-3.2-3B-Instruct` is license-gated (access requests
disabled on Kaggle/HF) — the serving baseline uses **Qwen/Qwen2.5-3B-Instruct** (Apache-2.0,
same 3B GQA class). `MODEL=` stays configurable in `run_vllm.sh`.

## 1. vLLM serving (`vllm bench serve`, model Qwen/Qwen2.5-3B-Instruct, ctx 8192)

| metric | value |
|---|---|
| output tok/s (mean) | **168.14** (peak 240.00) |
| TTFT p50 / p99 (ms) | 1242.84 / 2447.16 (mean 1062.08) |
| TPOT mean / p50 / p99 (ms) | 38.06 / 36.85 / 45.18 |
| requests/s @ concurrency 8 | **1.31** |
| total token throughput (tok/s) | 840.69 |
| peak VRAM (MiB) | ≈12 365 / 15 518 (nvidia-smi at end of run) |

Workload: `--dataset-name random --num-prompts 100 --random-input-len 512
--random-output-len 128 --max-concurrency 8` — 100/100 requests (51 200 input +
12 800 generated tokens). Two independent runs agreed within ±0.3 %.

## 2. HexCore kernel (`bench_paged_attention`, first-ever public GPU run — one layer per launch)

| precision | config | decode latency (µs/launch) | eff. DRAM BW (GB/s) | % of T4 peak (320 GB/s) | KV bytes/token |
|---|---|---|---|---|---|
| FP16 | batch=32, seqlen=512 | 2196.2 | 30.6 | 9.6 % | 4096 |
| INT4 | batch=32, seqlen=512 | **1236.9** | 20.3 | 6.3 % | 1024 |
| FP16 | batch=32, seqlen=2048 | 5114.4 | 52.5 | 16.4 % | 4096 |
| INT4 | batch=32, seqlen=2048 | 4985.0 | 20.2 | 6.3 % | 1024 |
| INT2 | — (not in this sweep) | — | — | — | 512 |

- **INT4 vs FP16 @ seqlen=512: 1.78× faster** (and 4× smaller KV) — the quantized path
  wins both axes at short contexts.
- batch=128 rows: SKIPPED by the memory guard on 16 GB (FP16 needs 34.4 GB arena;
  INT4 needs 12.9 GB — just over the 20 % headroom threshold at 15.5 GB free).
- Build chain: CMake + CUDA 13 compiled all kernels for sm_75 cleanly
  (link fix `4bbd2a2`, output-dir fix `8060759`).

## 3. KV-cache capacity @ same VRAM (derived)

| context | fp16 KV (vLLM) | INT4 (HexCore) | INT2 (HexCore) |
|---|---|---|---|
| 8k | 32 MB / seq | 8 MB / seq | 4 MB / seq |
| 32k | 128 MB / seq | 32 MB / seq | 16 MB / seq |
| max seqs in 10 GB KV budget | 320 (@8k) / 80 (@32k) | 1280 (@8k) / 320 (@32k) | 2560 (@8k) / 640 (@32k) |

## 4. Takeaways (3 bullets, honest)

1. **Serving baseline** (vLLM 0.35/V1, T4): 3B-class model at ~168 output tok/s,
   1.31 req/s @ concurrency 8, ctx 8k — the user-visible bar a HexCore serving stack
   would be compared against.
2. **Quantization wins both axes at short context**: INT4 decode is 1.78× faster than
   FP16 at seqlen=512 while carrying 4× less KV memory; at seqlen=2048 latency is
   parity (1.03×) but the memory advantage persists — same VRAM fits 4×/8× more
   8k sequences (INT4/INT2 vs fp16 KV).
3. **Honest gap**: effective DRAM bandwidth is 6–16 % of T4 peak vs 70 %+ for tuned
   kernels — the bandwidth-optimization roadmap (in-kernel `lse`, split-K tuning,
   vectorized loads) is where future rank gains on FlashInfer-Bench will come from.
