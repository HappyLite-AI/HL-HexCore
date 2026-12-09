# HL-HexCore — Marketing & Launch Kit

> Foydalanish: quyidagi matnlar tayyor-post. Havolalarni bosib, kerakli joyga joylashtiring.
> Barcha raqamlar real (public Tesla T4 run, 2026-12-09) — hech narsa o'ylab topilmagan.

## 0. Assets (barcha postlar uchun)

| Asset | URL |
|---|---|
| GitHub repo | https://github.com/HappyLite-AI/HL-HexCore |
| Benchmark results (README §4) | https://github.com/HappyLite-AI/HL-HexCore#4-benchmarks--results-public-tesla-t4-runs |
| Repro: Colab | https://colab.research.google.com/github/HappyLite-AI/HL-HexCore/blob/main/benchmarks/colab/HL_HexCore_Benchmark_Colab.ipynb |
| Repro: Kaggle run (vs vLLM) | https://www.kaggle.com/code/happylite/hl-hexcore-vs-vllm-t4-head-to-head |
| Kaggle model card | https://www.kaggle.com/models/happylite/hl-hexcore |
| PyPI wheel | https://pypi.org/project/hl-hexcore/ |
| FlashInfer-Bench PR | https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace/discussions/320 |
| Validation run (Kaggle) | https://www.kaggle.com/code/happylite/hl-hexcore-flashinfer-bench-validation |
| Leaderboard | https://bench.flashinfer.ai/ |

**Tagline:** *4–8× more sequences in the same VRAM. 1.78× faster decode. One click to reproduce.*

## 1. Hacker News — "Show HN"

**Title:** `Show HN: HL-HexCore – 4-bit paged KV cache, 1.78x faster decode on the same GPU (C++20/CUDA)`

**Body:**

> Hi HN! We built HL-HexCore, a KV-cache + attention engine for long-context LLM serving, and just published its first public GPU benchmark runs.
>
> The core idea: KV cache is the memory wall of inference. At FP16 a Llama-3-8B sequence needs 4,096 bytes/token of KV; our INT4 paged layout needs 1,024 (INT2: 512). On a 16 GB card that's 4–8× more concurrent sequences — or 4–8× longer contexts. And because decode is memory-bound, the smaller KV is also faster: 1.24 ms vs 2.20 ms per layer decode at batch 32 / seq 512 on a Tesla T4 (1.78×).
>
> The engineering is deliberately audit-friendly: C++20, zero framework deps, a heapless slab allocator (grow_sequence at 42.6 ns, 23.5M ops/s), an O(1) immutable prefix-sharing cache (RadixCache) with copy-on-write blocks (share_block at 192 ns), and a drop-in FlashInfer-style CUDA kernel. Every headline number is reproducible via a free Colab/Kaggle notebook — no simulated data.
>
> We also submitted kernels to FlashInfer-Bench (the public paged-decode leaderboard) and completed a vLLM head-to-head on the same hardware. Honest status: we're a memory/allocator/kernel layer, not a serving stack yet — vLLM gives 168 tok/s on Qwen2.5-3B today; our play is the 4–8× capacity knob underneath stacks like it.
>
> Feedback especially welcome on the INT2 path (512 B/token, layout-validated, timing sweep next) and on which serving integration you'd want first (vLLM plugin vs standalone server).
>
> GitHub: https://github.com/HappyLite-AI/HL-HexCore
> Reproduce in one click: https://colab.research.google.com/github/HappyLite-AI/HL-HexCore/blob/main/benchmarks/colab/HL_HexCore_Benchmark_Colab.ipynb

## 2. Reddit

### r/LocalLLaMA (title)

`[Project] HL-HexCore: 4-bit paged KV cache = 4x more sequences in VRAM, 1.78x faster decode on T4 — public reproducible runs`

### r/LocalLLaMA (body)

> We just published the first public benchmark runs of HL-HexCore, our C++20/CUDA KV-cache + attention engine:
>
> - **INT4 KV decode: 1.24 ms vs FP16 2.20 ms** (1.78× faster, batch 32 / seq 512, Tesla T4, one attention layer)
> - **1,024 B/token vs 4,096 B/token** — the same 10 GB KV budget fits 1,280 sequences of 8k tokens instead of 320 (INT2: 2,560)
> - **Prefix sharing that scales**: RadixCache clone is O(1); share_block at 192 ns/call measured
> - Everything reproducible in a free notebook: [Colab](colab-link) · [Kaggle run vs vLLM](kaggle-run-link)
>
> We also submitted GQA paged-decode kernels to FlashInfer-Bench ([PR](hf-pr-link)). Honest status page with what's real and what's roadmap: [benchmarks/STATUS.md](status-link). Would love feedback from people running long-context workloads — especially on whether INT2 (512 B/token) is worth the accuracy study for your use cases.

### r/MachineLearning (title)

`[D] Quantized paged KV cache: measured 1.78x decode speedup and 4x capacity on commodity T4 — with one-click repro`

### r/cuda (title)

`Paged attention kernel + quantized KV (INT4/INT2) — public T4 numbers, online-softmax two-pass, seeking review`

## 3. X/Twitter thread

> 1/ KV cache is the memory wall of LLM inference. We built HL-HexCore: a paged, prefix-sharing, quantized (FP16/INT4/INT2) KV engine in C++20 + CUDA. First public GPU runs just landed — every number reproducible in one click. 🧵
>
> 2/ On a Tesla T4 (yes, the $0.5/hr card): INT4 KV decode runs 1.78× FASTER than FP16 (1.24 ms vs 2.20 ms per layer, batch 32, seq 512). Smaller KV = less memory traffic = faster decode. Memory-bound workloads reward compression doubly.
>
> 3/ The capacity math is the real prize: 4,096 → 1,024 B/token (INT4) → 512 B/token (INT2). Same VRAM: 4–8× more concurrent sequences. Long context stops being a memory problem and becomes a compute problem.
>
> 4/ Sharing matters too: our RadixCache clone is O(1), prefix blocks are copy-on-write, share_block() = 192 ns measured. Multi-turn agents and shared-system-prompt serving get cheaper for free.
>
> 5/ Reproduce it yourself: Colab badge on the repo, or the Kaggle head-to-head run vs vLLM. We also submitted kernels to FlashInfer-Bench (public paged-decode leaderboard). Repo: https://github.com/HappyLite-AI/HL-HexCore
>
> 6/ Honest status: we're the memory/allocator/kernel layer — not a full serving stack yet (vLLM baseline measured at 168 tok/s on the same box). Next: INT2 accuracy study + serving integration. Star/watch to follow along. ⭐

## 4. LinkedIn (short)

> Proud to share the first public benchmark results for HL-HexCore — our C++20/CUDA KV-cache engine for long-context LLM serving.
>
> On commodity GPU hardware (NVIDIA Tesla T4): 1.78× faster decode than FP16 and 4–8× more sequences in the same memory, via quantized paged KV (INT4/INT2) + O(1) prefix sharing.
>
> Every number is reproducible with a free notebook — no simulated data. We believe benchmark credibility is the product: https://github.com/HappyLite-AI/HL-HexCore
>
> #AI #LLM #CUDA #InferencePerformance #OpenSource

## 5. Submission checklist

| # | Channel | Post asset | Status |
|---|---|---|---|
| 1 | Hacker News — Show HN | §1 | ready to post |
| 2 | Reddit r/LocalLLaMA | §2 | ready to post |
| 3 | Reddit r/MachineLearning | §2 | ready to post |
| 4 | Reddit r/cuda | §2 | ready to post |
| 5 | X/Twitter thread | §3 | ready to post |
| 6 | LinkedIn | §4 | ready to post |
| 7 | Discord: CUDA MODE #showcase | short §3 version | ready |
| 8 | Discord: vLLM #general | head-to-head + integration question | ready |
| 9 | HF flashinfer-trace PR | [PR #320](https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace/discussions/320) | ✅ OPEN |
| 10 | awesome-cuda-kernels PR | repo link + T4 numbers | ready |
| 11 | Papers with Code — add to benchmark pages | STATUS.md links | ready |
| 12 | bench.flashinfer.ai | solutions submitted | ✅ in review queue |
| 13 | Artificial Analysis | needs hosted endpoint + contact form | ⏳ blocked on API |
| 14 | MLPerf Inference | membership-gated | ⏳ prep tracked |

## 6. Launch-day order (recommended)

1. HN Show HN first (US morning, 08:00–10:00 ET).
2. Reddit r/LocalLLaMA + X thread 1–2 h later (HN link as social proof).
3. r/MachineLearning + r/cuda next day.
4. Discord cross-posts same day as HN.
5. LinkedIn 24 h later with early traction numbers.

> Post yuborishdan oldin GitHub repo'ga ⭐ so'rang — HN'da birinchi 2 soatdagi ball muhim.
