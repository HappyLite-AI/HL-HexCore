# Results template — HL-HexCore vs vLLM (fill on the T4)

Date: ________  GPU: ________  Driver/CUDA: ________  vLLM: ________

## 1. vLLM serving (`run_vllm.sh`, model __________, ctx ____)

| metric | value |
|---|---|
| output tok/s (mean) | |
| TTFT p50 / p99 (ms) | |
| end-to-end latency p50 / p99 (ms) | |
| requests/s @ concurrency 8 | |
| peak VRAM (MiB) | |

## 2. HexCore kernel (`run_hexcore.sh`)

| precision | decode latency (µs) | eff. DRAM BW (GB/s) | % of peak | KV bytes/token |
|---|---|---|---|---|
| FP16 | | | | 4096 |
| INT4 | | | | 1024 |
| INT2 | | | | 512 |

## 3. KV-cache capacity @ same VRAM (derived)

| context | fp16 KV (vLLM) | INT4 (HexCore) | INT2 (HexCore) |
|---|---|---|---|
| 8k | 32 MB / seq | 8 MB / seq | 4 MB / seq |
| 32k | 128 MB / seq | 32 MB / seq | 16 MB / seq |
| max seqs in 10 GB KV budget | | | |

## 4. Takeaways (3 bullets, honest)

1.
2.
3.
