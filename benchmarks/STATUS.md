# Benchmark participation — status board

Goal: *“hammasiga qatnashaylik”* — enter every benchmark that fits HL-HexCore.
This directory holds every submission kit. Status as of 2026-12-08:

| # | Benchmark | What it measures | Status | Where |
|---|---|---|---|---|
| 1 | **vLLM head-to-head (T4)** | serving tok/s + KV memory vs vLLM | ✅ **DONE — first T4 run 2026-12-09** (vLLM 168.1 out tok/s @conc8; kernel: INT4 **1.78× faster than FP16** @seq512, 4× less KV) | [`RESULTS_TEMPLATE.md`](vllm-vs-hexcore/RESULTS_TEMPLATE.md) · [run](https://www.kaggle.com/code/happylite/hl-hexcore-vs-vllm-t4-head-to-head) |
| 2 | **FlashInfer-Bench** | public kernel leaderboard, GQA paged decode | 🟡 **validation kernel running** — ps64 definition currently has **0 solutions** (would rank **#1**), ps1 has 8 (2 of them fail correctness) | [validation run](https://www.kaggle.com/code/happylite/hl-hexcore-flashinfer-bench-validation) · [leaderboard](https://bench.flashinfer.ai/) |
| 3 | **MLPerf Inference** | industry-standard serving/accuracy suite | ⚪ **gated — registration required first** | checklist below |
| 4 | **Artificial Analysis** | API-provider quality/perf rankings | ⚪ **blocked — ranks hosted endpoints, not libraries** | see note below |

Honest rank expectations *today*: bandwidth utilization 8–17 % vs 70 %+ for
tuned kernels → FlashInfer-Bench `fast_0.95 ≈ 0` until the optimization
roadmap lands (see `docs/` and CHANGELOG). The value of entering now is (a) the
mechanism is proven end-to-end, (b) every future optimization shows up as a
rank delta on a public board.

(The host-allocator benchmark docs live in `README.md` in this directory.)

---

## 1 · vLLM head-to-head — run this first (no gate, just a GPU)

```bash
cd benchmarks/vllm-vs-hexcore
./run_vllm.sh        # serving baseline
./run_hexcore.sh     # kernel + memory numbers
# fill RESULTS_TEMPLATE.md
```

## 2 · FlashInfer-Bench — validate, then submit

```bash
cd benchmarks/flashinfer-bench
./validate.sh        # GPU machine; PASS/FAIL per solution
# then: PR to huggingface.co/datasets/flashinfer-ai/flashinfer-trace
#       + post in Slack #flashinfer-bench
```

Details, caveats and the exact PR steps: `flashinfer-bench/README.md`.

## 3 · MLPerf Inference — registration checklist

MLPerf is **not self-serve**: submissions come from organizations, not
individuals. Everything that must happen *before* we can submit:

- [ ] Organization joins **MLCommons** (membership:
      [mlcommons.org/join](https://mlcommons.org/join) — paid tiers; a small
      company/individual tier exists).
- [ ] Sign the **CLA** and the **trademark / logo agreements**
      ([policies](https://github.com/mlcommons/policies)).
- [ ] Join the **Inference Solutions WG** — rules require ≥ **8 weeks** of
      participation before a submission deadline.
- [ ] Pick a division: our INT2 KV likely lands in **Open** (accuracy rules
      for Closed: Llama-2-70B 99 % / 99.9 % exactness); INT4 may fit Closed.
- [ ] Hardware: Datacenter rules need ECC + networking compliance; T4-class
      results have historically gone through **Edge/Client** rounds — check
      the current round's system list.
- [ ] Deadlines: two rounds/year (v6.0 closed 2026-02-13). Confirm the next
      round at [docs.mlcommons.org/inference/submission](https://docs.mlcommons.org/inference/submission/)
      — realistically **2027** for us.
- [ ] Tooling: LoadGen must run unmodified; prepare result tarballs per the
      Submission Guidelines.

Everything above is organizational work — none of it can be done from this
repo. Once membership exists, a `benchmarks/mlperf/` kit (scenario configs +
LoadGen harness wrapper) gets added here.

## 4 · Artificial Analysis

The [Artificial Analysis](https://artificialanalysis.ai/) LLM benchmark ranks
**API providers** — you need a hosted OpenAI-compatible endpoint they can call.
Not applicable while HexCore is a library. Revisit when/if HappyLite offers an
API. (Their methodology does measure serving speed/price at fixed quality —
useful as the *target* for #1 and #2 numbers meanwhile.)
