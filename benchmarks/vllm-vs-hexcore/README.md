# HL-HexCore vs vLLM — head-to-head on one GPU (T4)

Practical, no-gate comparison in the spirit of the project roadmap item
*"Benchmark against vLLM head-to-head on T4"*:

| Axis | vLLM side | HL-HexCore side |
|---|---|---|
| What runs | full serving stack (`vllm bench serve`, random dataset) | decode paged-attention kernel (`build/bin/bench_paged_attention`) |
| Metrics | end-to-end decode tok/s, TTFT, p99 latency @ ctx 4k/8k | kernel latency, effective DRAM bandwidth, KV bytes/token (FP16/INT4/INT2) |
| Why both | user-visible serving numbers | kernel numbers that isolate the KV-cache win |

The honest comparison is **two-level**: vLLM cannot call HexCore's kernel (not
wired into vLLM), and HexCore is not a serving stack. So we report:

1. **Serving baseline** — vLLM on this GPU (numbers users would experience).
2. **Kernel + memory** — HexCore decode latency and, more importantly,
   **KV-cache memory per token**, where INT4/INT2 is the structural advantage
   vLLM (fp8/fp16 KV) cannot match at the same context length.

## Prerequisites

* NVIDIA T4 (or any sm_75+ GPU), CUDA toolkit, driver.
* `pip install vllm` (needs ~10 GB disk) — for the serving side.
* HL-HexCore built: `cmake -S . -B build && cmake --build build -j`
  (gives `build/bin/bench_paged_attention`).

## Run

```bash
# 1) serving side (script starts/stops the server itself)
./run_vllm.sh                       # MODEL=... CTX=8192 N_PROMPTS=100 ./run_vllm.sh

# 2) kernel side
./run_hexcore.sh                    # builds if needed, runs the decode bench
```

Fill `RESULTS_TEMPLATE.md` from both outputs and paste into the repo release
notes / Kaggle card §4 once numbers exist.

## KV-cache memory math (the headline table)

KV bytes per token = `2 (K,V) × num_kv_heads × head_dim × dtype_bytes`.

| dtype | Llama-3-8B (8 kv heads, d=128) | per 8k context | per 32k context |
|---|---|---|---|
| fp16 (vLLM default KV) | 4 096 B | 32 MB | 128 MB |
| fp8 KV (vLLM option) | 2 048 B | 16 MB | 64 MB |
| **HexCore INT4** | **1 024 B** | **8 MB** | **32 MB** |
| **HexCore INT2** | **512 B** | **4 MB** | **16 MB** |

Same model, same batch: HexCore INT4 fits **4×** the context of fp16 KV in the
same VRAM (measured end-to-end numbers go in the template).
