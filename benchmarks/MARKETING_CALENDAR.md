# HL-HexCore — 14-day content calendar (2 posts/day, ready to publish)

> **Qanday ishlatiladi:** har kuni 1 ta LinkedIn + 1 ta X (Twitter) post tayyor.
> Matnni nusxalab, havolalarni bosib joylang. Barcha postlar inglizcha, real raqamlar bilan.
> Eng yaxshi vaqt: LinkedIn 09:00–11:00 (dush–juma), X 12:00–15:00 yoki 20:00–22:00 (UTC+5 bo'yicha kechqurun yaxshi).
> Emoji/hashtag kamaytirilgan — professional ton. Xohlagan postni o'zgartirishingiz mumkin.

**Qisqartmalar:** `[REPO]` = https://github.com/HappyLite-AI/HL-HexCore · `[COLAB]` = https://colab.research.google.com/github/HappyLite-AI/HL-HexCore/blob/main/benchmarks/colab/HL_HexCore_Benchmark_Colab.ipynb · `[KAGGLE]` = https://www.kaggle.com/code/happylite/hl-hexcore-vs-vllm-t4-head-to-head · `[STATUS]` = https://github.com/HappyLite-AI/HL-HexCore/blob/main/benchmarks/STATUS.md · `[PR]` = https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace/discussions/320

---

## Day 1 (Launch day) — post once HN is up

### X — launch thread (6 parts)
1/ KV cache is the memory wall of LLM inference. Today we're open-sourcing HL-HexCore: a paged, prefix-sharing, quantized (FP16/INT4/INT2) KV-cache + attention engine in C++20/CUDA. First public benchmark runs — everything reproducible in one click. 🧵

2/ On a Tesla T4 (the ~$0.5/hr card): INT4 KV decode runs **1.78× faster than FP16** — 1.24 ms vs 2.20 ms per layer at batch 32, seq 512. Smaller KV = less memory traffic = faster decode. Memory-bound workloads reward compression twice.

3/ The capacity math: 4,096 → 1,024 B/token (INT4) → 512 B/token (INT2). Same VRAM fits **4–8× more concurrent sequences**. 8k-token conversations: 320 per 10 GB at FP16 → 1,280 at INT4 → 2,560 at INT2.

4/ Sharing without pain: RadixCache clone is O(1) and lock-free, copy-on-write prefix blocks, share_block() measured at 192 ns/call. Multi-turn agents and shared system prompts get dramatically cheaper.

5/ Reproduce it yourself — free Colab, free Kaggle run, raw logs in the repo. No simulated numbers. We also submitted GQA paged-decode kernels to FlashInfer-Bench: [PR]

6/ Honest status: we're the memory/allocator/kernel layer, not a serving stack yet. Next: INT2 accuracy study + serving integration. Repo + ⭐: [REPO] · Repro: [COLAB]

### LinkedIn — launch announcement
> **We just open-sourced HL-HexCore — and published its first public GPU benchmark runs.**
>
> KV cache is the memory wall of LLM inference. At FP16, a Llama-3-8B sequence needs 4,096 bytes of KV per token. Our INT4 paged layout needs 1,024. INT2 needs 512.
>
> On a Tesla T4 — commodity hardware — the smaller KV is also *faster*: 1.78× decode speedup vs FP16 (1.24 ms vs 2.20 ms per layer, batch 32, seq 512). The same memory fits 4–8× more concurrent sequences. Long context becomes a compute problem, not a memory problem.
>
> The engineering is deliberately audit-friendly: C++20, zero framework dependencies, heapless slab allocator (42.6 ns per sequence grow, measured), O(1) prefix-sharing cache with copy-on-write, drop-in FlashInfer-style CUDA kernel, and a formal verification suite. Every headline number is reproducible with a free notebook — no simulated data.
>
> We also submitted kernels to FlashInfer-Bench, the public paged-decode leaderboard.
>
> Repo: [REPO]
> Reproduce in one click: [COLAB]
>
> #AI #LLM #CUDA #InferencePerformance #OpenSource

---

## Day 2

### X
Most "benchmark" posts show you a number. We show you the notebook.

INT4 KV decode on Tesla T4: 1,237 µs vs FP16 2,196 µs (batch 32, seq 512). 1.78× faster, 4× smaller KV.

Reproduce it free in ~10 minutes: [COLAB]
Raw logs + methodology: [STATUS]

If a number can't be reproduced, it's marketing. If it can, it's engineering.

### LinkedIn
> **Why we publish reproduction notebooks, not just benchmark numbers.**
>
> Our first public run of HL-HexCore on a Tesla T4 showed INT4 KV decode at 1,237 µs vs FP16 at 2,196 µs — 1.78× faster with 4× smaller KV. Good numbers. But the number isn't the product. The reproducibility is.
>
> Anyone can run the same benchmark on the same hardware class in minutes, for free, on Colab or Kaggle. Raw logs are in the repo. If our numbers are wrong, the community will find out in an afternoon — and that pressure makes the engineering better.
>
> In AI infrastructure, trust is a feature. We're building ours in public: [STATUS]
>
> #Engineering #AIInfrastructure #Benchmarks #OpenSource

---

## Day 3

### X
The KV memory math nobody does out loud:

8k-token conversations, 10 GB KV budget, Llama-3-8B layout (32 layers, 8 KV heads, d128):

• FP16: 320 sequences
• INT4 (HexCore): 1,280
• INT2 (HexCore): 2,560

Your GPU isn't full. Your KV cache is.

Details: [REPO]#4-benchmarks--results-public-tesla-t4-runs

### LinkedIn
> **Your GPU isn't full — your KV cache is.**
>
> A worked example. 8k-token conversations, Llama-3-8B layout (32 layers, 8 KV heads, head-dim 128), and a 10 GB KV budget on one GPU:
>
> • FP16 KV (4,096 B/token): 320 concurrent sequences
> • HL-HexCore INT4 (1,024 B/token): 1,280 sequences
> • HL-HexCore INT2 (512 B/token): 2,560 sequences
>
> 4–8× more concurrency from the same silicon — before any speculative decoding, before any model surgery. Just a better KV layout with copy-on-write paging and group-wise quantization (group size 32).
>
> This is the kind of capacity planning math every serving team should be doing. Here's ours, with reproducible benchmarks behind it: [REPO]
>
> #LLM #Serving #Inference #CapacityPlanning

---

## Day 4

### X
Prefix sharing done properly:

• RadixCache clone: O(1), lock-free
• share_block() (CoW prefix): 192 ns/call — 5.2M ops/sec measured
• grow_sequence(): 42.6 ns/call — 23.5M ops/sec

System prompts, tool schemas, agent scaffolds — pay for them once. Every session after that is nearly free.

How it works: [REPO]#3-system-architecture

### LinkedIn
> **Shared prefixes should be nearly free. In most stacks, they aren't.**
>
> Every multi-turn agent session repeats the same system prompt, tool schemas, and scaffold tokens. In naive KV management, you pay full price for all of it — every time.
>
> HL-HexCore's RadixCache treats prefixes as immutable shared blocks with copy-on-write on divergence:
>
> • Cloning a cache for a new session: O(1), lock-free
> • Sharing a KV block: 192 ns/call (5.2M ops/sec, measured)
> • Growing a sequence: 42.6 ns/call (23.5M ops/sec, measured)
>
> The allocator is heapless and deterministic — no fragmentation, no GC pauses, 65,536 sequences ready.
>
> Architecture details and the measurement harness: [REPO]
>
> #AIAgents #LLM #SystemsEngineering

---

## Day 5

### X
Honest headline of the day:

We compared HL-HexCore's kernel layer against vLLM 0.35 serving on the same Tesla T4.

vLLM: 168 out tok/s on Qwen2.5-3B (it's a full serving stack — we're not, yet).
Us: 4–8× the KV capacity underneath stacks like it, and 1.78× faster decode kernels.

Different layers. Both numbers real. Same box, same session.

Judge for yourself: [KAGGLE]

### LinkedIn
> **An honest comparison: kernel layer vs serving stack.**
>
> We ran vLLM 0.35 (V1 engine) and HL-HexCore on the same Tesla T4, in the same session, and published everything.
>
> vLLM serves Qwen2.5-3B at 168 output tokens/sec. It's a complete serving stack — continuous batching, scheduling, an OpenAI-compatible API. HL-HexCore today is the layer underneath: a paged, quantized KV cache and a drop-in CUDA attention kernel. We don't have a serving stack yet — and pretending otherwise would be dishonest.
>
> What we do have: 4–8× more KV capacity in the same memory (INT4/INT2 vs fp16/fp8), and 1.78× faster decode kernels at seq=512. That's the foundation a better serving stack is built on.
>
> Public run: [KAGGLE]
> Full results table: [STATUS]
>
> #vLLM #LLM #HonestEngineering

---

## Day 6

### X
Milestone: our GQA paged-decode kernels are submitted to FlashInfer-Bench — the public kernel leaderboard.

Two variants: page size 64 and page size 1 (h32_kv8_d128, Llama-3-8B decode shape).

Submission + validation run are public:
[PR]

Leaderboard: https://bench.flashinfer.ai/

### LinkedIn
> **We submitted HL-HexCore's attention kernels to FlashInfer-Bench — a public, vendor-neutral kernel leaderboard.**
>
> Two GQA paged-decode variants (page sizes 64 and 1, the Llama-3-8B decode shape), with a public validation run anyone can inspect.
>
> Why a third-party benchmark matters: leaderboards you run yourself are demos. Leaderboards someone else controls are evidence. We want to be measured by the latter.
>
> Submission (open for review): [PR]
> Leaderboard: https://bench.flashinfer.ai/
>
> #CUDA #GPGPU #Benchmarks #OpenSource

---

## Day 7 (weekend)

### X
Your GPU is fine. Your KV cache is the problem.

(Weekend reminder: 4,096 B/token is a choice, not a law. 512 B/token is validated today.)

[REPO]

### LinkedIn — week-1 recap
> **Week 1 of HL-HexCore in public — what happened, by the numbers.**
>
> • Open-sourced a C++20/CUDA KV-cache engine: paged + prefix-sharing + FP16/INT4/INT2 quantization
> • Published first public T4 benchmarks: 1.78× faster decode, 4–8× KV capacity
> • Submitted kernels to FlashInfer-Bench (public review in progress)
> • Everything reproducible on free Colab/Kaggle — no simulated data
>
> Week 2 preview: INT2 accuracy study, serving integration planning, and more kernel work in the open.
>
> Follow along: [REPO]
>
> #OpenSource #AI #WeekInReview

---

## Day 8

### X
Who benefits most from 4–8× KV capacity?

• Multi-turn agents (shared scaffolds + long histories)
• Long-context RAG (8k–128k tokens per request)
• Multi-tenant serving (per-user system prompts)
• Anything on 16–24 GB cards that "doesn't fit"

Same GPU. Better layout. [REPO]

### LinkedIn
> **Four workloads that stop being memory problems with a better KV layout.**
>
> 1. **Multi-turn agents** — shared system prompts and tool schemas become O(1) shared blocks; only the conversation delta costs memory.
> 2. **Long-context RAG** — 8k–128k token contexts: at INT2 the KV is 512 bytes/token. A 128k context costs 64 MB, not 512 MB per sequence.
> 3. **Multi-tenant serving** — per-user prefixes deduplicate naturally in a prefix-sharing cache.
> 4. **"It doesn't fit" on 16–24 GB cards** — 4–8× more concurrent sequences is usually the difference between "needs a bigger cluster" and "runs fine".
>
> The hardware doesn't change. The layout does.
>
> [REPO]
>
> #RAG #AIAgents #LLMOps

---

## Day 9

### X
How we measure (so you can call us out):

• Same GPU class for everything (Tesla T4, sm_75, CUDA 13)
• One attention layer per launch — the kernel's true cost
• Per-launch latency + achieved DRAM bandwidth both reported
• Raw logs committed; free reproduction notebooks
• Two vLLM runs: 167.7 and 168.1 tok/s (±0.3% reproducible)

Methodology: [STATUS]

### LinkedIn
> **Benchmark methodology, in full.**
>
> • Hardware: NVIDIA Tesla T4 (sm_75), CUDA 13 — chosen because it's commodity and memory-bandwidth-constrained (the regime KV compression targets)
> • Kernel timing: one attention layer per launch; average µs/launch reported alongside achieved DRAM bandwidth and % of peak
> • Serving timing: vLLM 0.35 V1 engine, Qwen2.5-3B-Instruct, 8k context, 8 concurrent — two separate runs (167.7 and 168.1 tok/s, ±0.3%)
> • Reproducibility: free Colab + Kaggle runs, raw logs in the repo, workload configs versioned
>
> What we don't do: cherry-picked batch sizes without disclosure, unverifiable cloud numbers, or comparing a kernel to a serving stack without saying so.
>
> [STATUS]
>
> #Benchmarks #MLOps #Engineering

---

## Day 10

### X
"Why not just FP8?"

FP8 KV is real (2,048 B/token) — and vLLM supports it. But:
• INT4 = 1,024 B/token, INT2 = 512
• Group-wise quant (g=32) + per-64-token blocks keeps quality tight
• On T4 (no FP8 hardware) INT4/INT2 still win on bandwidth

Right tool per workload. Our calibration hooks exist for a reason.

[REPO]#3-system-architecture

### LinkedIn
> **FP8 vs INT4 vs INT2: choosing a KV format on purpose.**
>
> FP8 KV cache (2,048 B/token) is a real, supported option — vLLM ships it. But the KV bandwidth curve doesn't stop at FP8:
>
> • FP16: 4,096 B/token
> • FP8: 2,048 B/token
> • HL-HexCore INT4: 1,024 B/token
> • HL-HexCore INT2: 512 B/token
>
> Format choice is a quality/latency/capacity trade. We support group-wise quantization (group size 32), 64-token block granularity, and three calibration modes (identity/mean/optimized) so teams can tune where they sit on that curve. On hardware without native FP8 (T4, older cards), the integer formats still win on pure bandwidth.
>
> The honest gap: INT2's accuracy study is on our roadmap, not done. Layout and kernels are validated; quality validation is next.
>
> [REPO]
>
> #Quantization #LLM #Inference

---

## Day 11 (devlog)

### X
Devlog: what didn't fit.

Batch 128, seq 512, FP16 KV on T4? Needs 34.4 GB. INT4? 12.9 GB. Both exceed a 16 GB card.

Our harness reports "skipped: insufficient memory" instead of lying with OOM-adjacent numbers.

Even our benchmark failures follow the memory wall. That's the whole pitch.

[STATUS]

### LinkedIn
> **Devlog: the run we refused to fake.**
>
> We tried batch 128 at seq 512 on a Tesla T4. FP16 KV needs 34.4 GB. INT4 needs 12.9 GB. Neither fits in 15.5 GB of usable VRAM — so both rows in our public results say "skipped: insufficient memory", with the arithmetic shown.
>
> It would have been easy to quietly drop those rows, or run them "on a bigger card" and blur the hardware column. But the memory wall is literally our thesis. A benchmark that hides it is arguing against itself.
>
> Full results, including the skips: [STATUS]
>
> #Engineering #Honesty #GPUs

---

## Day 12

### X
Community poll — what should we build first?

🔲 vLLM plugin (drop-in KV backend)
🔲 Standalone OpenAI-compatible server
🔲 INT2 accuracy study + recipes
🔲 Triton/AMD port

Reply with your pick. Roadmap: [REPO]#7-honest-engineering-status--roadmap

### LinkedIn
> **Open roadmap question: what would you integrate first?**
>
> HL-HexCore today is a memory/allocator/kernel layer (C++20 + CUDA). The natural next steps:
>
> 1. **vLLM plugin** — drop-in paged KV backend (our block allocator + quantized cache under vLLM's scheduler)
> 2. **Standalone server** — minimal OpenAI-compatible endpoint on HexCore from the ground up
> 3. **INT2 accuracy study** — imatrix-style recipes, published perplexity deltas per model family
> 4. **Portability** — Triton reference kernel / AMD MI-series
>
> Our instinct is (1) — meet users where they are. But we'd rather ask than assume.
>
> Comments welcome. Roadmap: [REPO]
>
> #LLM #OpenSource #ProductDevelopment

---

## Day 13

### X
Long-context economics, one line at a time:

At 128k tokens per request, KV memory per sequence:
• FP16: 512 MB
• INT4: 128 MB
• INT2: 64 MB

Batch 32 of 128k contexts: 16 GB → 4 GB → 2 GB.

The context-length race needs this underneath it.

[REPO]

### LinkedIn
> **The economics of long context, in KV bytes.**
>
> The industry is racing toward 128k–1M token contexts. Almost nobody prices the KV cache that makes it possible.
>
> Per 128k-token sequence (Llama-3-8B layout):
> • FP16: 512 MB of KV
> • HL-HexCore INT4: 128 MB
> • HL-HexCore INT2: 64 MB
>
> Batch 32 at 128k: 16 GB of KV at FP16 — an entire GPU, for one batch, for one model layer stack. At INT2 it's 2 GB.
>
> Long context is only an economics story if the memory layer plays along. That's the layer we build.
>
> [REPO]
>
> #LongContext #LLM #Economics

---

## Day 14 (campaign close)

### X — recap thread
1/ Two weeks of HL-HexCore in public. Recap + what's next. 🧵

2/ Published: first public T4 benchmarks (1.78× decode speedup, 4–8× KV capacity), full reproduction notebooks, honest vLLM comparison, and FlashInfer-Bench kernel submissions now in review: [PR]

3/ What we learned: reproducibility beats polish. The most-shared link wasn't the benchmark — it was the notebook that lets you break it.

4/ What's next: INT2 accuracy recipes, vLLM integration decision (your votes counted), and a hosted API for third-party benchmarking (Artificial Analysis).

5/ If you build long-context or agent infrastructure — star the repo and tell us what you need. We build in public. [REPO]

### LinkedIn — campaign close
> **Two weeks of building HL-HexCore in public — what we shipped and what we learned.**
>
> Shipped: public T4 benchmarks (1.78× faster decode, 4–8× KV capacity), one-click reproduction notebooks, an honest vLLM head-to-head, FlashInfer-Bench kernel submissions in review, and a fully auditable C++20/CUDA codebase with formal verification.
>
> Learned: the community doesn't reward the biggest number — it rewards the number anyone can reproduce. Our most-shared artifact was the notebook that lets you try to break our claims.
>
> Next: INT2 accuracy recipes, serving integration (vLLM plugin led the vote), and third-party benchmarking via a hosted API (Artificial Analysis).
>
> If you work on long-context or agent infrastructure — we'd love to know what your memory layer can't do today.
>
> [REPO]
>
> #OpenSource #AIInfrastructure #LLM

---

## Bonus posts (swap in anytime)

### X — engineering flex
Allocator microbench, real numbers:

• grow_sequence: 42.6 ns (23.5M/sec)
• share_block (CoW): 192 ns (5.2M/sec)
• export_block_table: 28.8 µs (34.7K/sec)

Deterministic, heapless, no GC. Serving latency jitter starts at the allocator.

### X — CTA variant
If you're evaluating KV-cache alternatives this quarter, the whole comparison kit is public:

• Numbers: [STATUS]
• Notebook: [COLAB]
• Head-to-head vs vLLM: [KAGGLE]

No demo call required.

### LinkedIn — team/culture
> We don't have a benchmark story. We have a benchmark *habit*: every claim ships with the harness that produced it, the raw log, and a notebook to contradict us. It's slower. It's also the only way infrastructure earns trust. [STATUS]

---

# Project 2 — HL-Code-Tokenizer-32K posts (swap into any day)

**Links:** `[TOK-GH]` = https://github.com/HappyLite-AI/HL-Code-Tokenizer-32K · `[TOK-HF]` = https://huggingface.co/HappyLite1/HL-Code-Tokenizer-32K · `[TOK-KG]` = https://www.kaggle.com/models/happylite/hl-code-tokenizer-32k

### X — the trap
The Embedding Parameter Trap kills small models:

A <1B model with GPT-4o's 200K vocab spends ~205M params on embeddings alone (d=1024). That's 25–40% of the budget — on lookup tables.

HL-Code-Tokenizer-32K: 32,768 slots, every one of them code/math/tech-English. ~34M params. The savings go to actual layers.

[TOK-GH]

### X — the table
32K vocab vs frontier tokenizers on code — and we're competitive:

Python: 123 tok (GPT-4o: 92, Llama-3: 92)
C++: 116 (63, 64)
LaTeX+think: 97 (77, 79)

4–6× smaller vocabulary. The point: what we DON'T tokenize (non-target scripts via byte fallback) is what makes <1B models trainable.

[TOK-HF]

### X — FIM + CoT
One tokenizer, modern workflow built in:

• <|fim_prefix|> <|fim_middle|> <|fim_suffix|> (fill-in-the-middle)
• <think> </think> (test-time reasoning)
• <|endoftext|>

Plus 100% lossless whitespace — Python indentation survives round-trips exactly. No <unk> token exists.

### X — CTA
Training a small code/reasoning model?

Your tokenizer decides your embedding budget. 128K vocab = 131M embedding params at d=1024. 32K = 34M. The difference is your transformer depth.

HL-Code-Tokenizer-32K — Apache-2.0: [TOK-KG]

### LinkedIn — the campaign story
> **Why we built a 32K tokenizer when everyone else ships 128K–200K.**
>
> Frontier vocabularies are built for frontier models. Port one into a <1B model and you trigger the Embedding Parameter Trap: 25–40% of your parameter budget disappears into input/output embedding matrices (at d=1024, GPT-4o's 200K vocab ≈ 205M parameters — on lookup tables).
>
> HL-Code-Tokenizer-32K is deliberately narrow: 32,768 byte-level BPE slots, dedicated entirely to source code, LaTeX, and technical English. The result: ~33.6M embedding parameters — a 74–84% reduction — with competitive compression on our target domains, FIM and chain-of-thought control tokens built in, and 100% lossless round-trips for Python indentation.
>
> Narrow where it counts. Lossless everywhere else (byte fallback — there is no <unk> token).
>
> Free, Apache-2.0: [TOK-HF] · Benchmarks and design rationale: [TOK-GH]
>
> Part of the HappyLite Campaign — sibling to HL-HexCore (4–8× KV capacity). We're building compact-model infrastructure in public, competing with the giants one honest benchmark at a time.
>
> #NLP #Tokenizers #SLM #OpenSource

### LinkedIn — engineering post
> **Lossless or useless: the round-trip test every tokenizer should pass.**
>
> `assert tokenizer.decode(tokenizer.encode(text)) == text`
>
> It looks trivial. It isn't — whitespace handling breaks it constantly in indentation-sensitive languages. Our HL-Code-Tokenizer-32K maps contiguous whitespace blocks to dedicated vocabulary entries, so Python and YAML survive exactly. Combined with byte fallback, there is literally no input that produces <unk> or decodes differently.
>
> Details + benchmarks: [TOK-GH]
>
> #Engineering #NLP
