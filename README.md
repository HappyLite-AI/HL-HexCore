# HL-HL-HexCore

**Author:** Rasuljanov Muhammadali
**License:** [Apache License 2.0](LICENSE)
**Version:** 0.22.0 (see [VERSIONING.md](VERSIONING.md) for what that number does and doesn't promise)

**Ultra-lightweight, zero-dependency Paged & Quantized (FP16/INT4/INT2) KV-Cache Engine in C++/CUDA.**

A component for LLM inference servers, in the same space as vLLM's
PagedAttention or TensorRT-LLM's KV-cache management: a block allocator
with prefix sharing, copy-on-write and LRU eviction, plus paged
attention kernels that read FP16, INT4 or INT2 KV blocks directly.

What "zero-dependency" means here, precisely:

| Part | Needs |
|---|---|
| `include/hexcore/host/` (allocator, metrics, exporter, prefetch, fault tolerance) | Header-only C++20. **Only the C++ standard library and POSIX** — no third-party code |
| `src/cuda/`, `include/hexcore/cuda/` (attention + quantization kernels) | CUDA toolkit (and a GPU to run) |
| `hexcore/` Python package (optional) | pybind11 (and PyTorch for the CUDA extension) |

This repository contains no automation: no scripts that call external
services, no auto-generated patches or posts, no CI secrets. It builds and
tests C++ code, nothing else. (The optional Prometheus exporter is a
local metrics *server*, bound to loopback by default.)

## Status: research/prototype. Not production-ready. Read this before using it.

This README exists to be honest about exactly what has and hasn't been
verified, because the gap between "code exists" and "code is safe to
deploy" is where production incidents come from. It is kept in sync
with the actual state of the repo — if a claim here looks stale,
trust `CHANGELOG.md` and the individual `*_REPORT.md` files over this
summary.

**One-line summary of what's actually true right now:** the CPU/host
side of this allocator (the part that runs no GPU code at all) has
been through real, adversarial, multi-round hardening — sanitizers,
fuzzing, static analysis, coverage measurement, ABI stability gating,
and deliberate stress-testing designed to break it — and is in
genuinely solid shape for its scope. **The GPU/CUDA kernels have been run on a
single GPU model so far (a Colab Tesla T4, sm_75), in the latest session
across all 24 verification stages with 0 failures**: decode and
chunked-prefill (including the opt-in split-K path, up to 128 splits, 8192-
and 65536-token contexts) match an independent CPU reference for
FP16/INT4/INT2; 400 randomized differential-fuzz cases plus a 10-minute
soak (1579 more cases, 10,518 checks) and the fixed stress scenarios
(concurrent streams, 512 slots, extreme numerics, NaN blast radius, illegal
parameters) all pass; the INT4/INT2 quantizer round-trips 486 (precision,
head_dim, group, data) combinations within half a quantization step (a
real bug there was found and fixed, see CHANGELOG); `compute-sanitizer`
`memcheck` and `racecheck` are clean on the attention tests, the fuzz and
the quantizer; the PyTorch extension passes 4/4. **They are correct on what
was tested but slow**: decode at 8k context reaches only ~25-53 GB/s of the
T4's ~320 GB/s, and INT4 saves memory but is **not faster** than FP16 today
(batch 32 x 2048 tokens: 5.06 ms vs 5.25 ms per layer launch). Raw outputs:
`tests/cuda/results/colab_t4_2026-12-05/` (latest) and the earlier folders.
See the table below for what is and is not covered. The two
halves are still not equally trustworthy; don't let the CPU side's rigor
imply anything about the CUDA side.

## What's real (built, run, and passing)

### Core allocator + host library

| Component | Verified how |
|---|---|
| `hexcore::host::KVCacheConfig` / `PagedKVCache` (CPU allocator) | Core of a 21-file host test suite (see below), 100% passing |
| `hexcore::host` exception hierarchy (`HexcoreOOMException`, `HexcoreInvalidBlockException`) + noexcept `try_*` status-code API | Dedicated tests, 100% passing |
| `hexcore::host::MetricsCollector` (cache hit rate, active block gauge, allocation latency) | Dedicated tests + integration coverage wired into the allocator |
| `hexcore::host::PrometheusExporter` (`prometheus_exporter.hpp`) | Real HTTP server over POSIX sockets, exposes metrics in Prometheus text format; tested end-to-end over a real loopback socket, confirmed with a real `curl` request. Binds to `127.0.0.1` by default, no authentication, 2 s per-client I/O timeouts (an idle connection can no longer block scrapes) — see `SECURITY.md` |
| `hexcore::host::LockFreeRingBuffer` + `SpeculativeAllocator` (predictive prefetch) | Race-free under ThreadSanitizer, including a 16-real-thread / 1.2M-operation stress test (8 independent producer/consumer pairs on small-capacity rings — see "Adversarial stress testing" below) |
| `hexcore::host::FaultTolerantKVCache` (canary/checksum detection + migration) | Dedicated tests; real measured CPU-side migration latency (p50 ~0.2us, see `benchmarks/README.md`) |
| `hexcore::host::check_available_memory()` / `verify_safe_to_allocate()` (opt-in OOM-killer mitigation) | New: see "The OOM-killer danger zone" below |
| `PagedKVCache::to_index(BlockId)` (signed-index safety) | Centralized, assert-guarded conversion; see `STATIC_ANALYSIS_REPORT.md` |
| **LRU eviction** (opt-in, `KVCacheConfig::enable_lru_eviction`) | Recently-freed blocks kept in an LRU pool, revivable via `share_block()`, reclaimed oldest-first by `allocate_block()`. 15-check test suite incl. explicit ordering verification, 0 Valgrind leaks |
| **Copy-on-write** (`copy_on_write_block()` / `try_copy_on_write_block()`) | Bookkeeping for safely writing to a shared block (prefix-cache/beam-search forking) — allocates+splices a new block only when actually shared. 21-check test suite, 0 Valgrind leaks |
| **Admission watermark** (opt-in, `KVCacheConfig::admission_watermark_fraction` + `has_admission_headroom()`) | Advisory new-sequence admission signal for a scheduler; never blocks growing an already-running sequence. 20-check test suite |

### Testing depth (host side)

**21 test files**, ASan+UBSan clean on both GCC 13 and Clang 18 under
`-Wall -Wextra -Werror -pedantic`. Two tests misuse the API *on purpose*
to demonstrate the documented thread-safety contract:
`test_concurrent_misuse` (takes strict turns between two threads using
only relaxed atomics, so accesses never overlap in real time yet have no
happens-before edge: ThreadSanitizer reports the race on every run, 30/30
measured, while plain and ASan builds run it safely, 0/40 failures; a
correctly synchronized version stays silent under TSan) and
`test_adversarial_contract_violation` (a real SPSC-contract violation,
compile-checked under ASan and judged under TSan only). An earlier
free-running version of `test_concurrent_misuse` was flaky: TSan caught
the race in only ~25% of runs on one core and ASan failed ~20% of runs.

`test_layout_consistency`, `test_paged_kv_cache`, `test_metrics`,
`test_exceptions_and_metrics`, `test_speculative_prefetch`,
`test_fault_tolerance`, `test_overflow_regression`,
`test_adversarial_boundaries`, `test_prometheus_exporter`,
`test_abi_stability`, `test_adversarial_contract_violation`,
`test_fuzz_paged_kv_cache`, `test_extreme_boundary_attacks`,
`test_extreme_concurrency_stress`, `test_memory_safety_preflight`,
`test_lru_eviction`, `test_copy_on_write`, `test_admission_watermark`,
`test_concurrent_misuse`, `test_combinatorial_stress`,
`test_prometheus_hardening`.

| Check | Result |
|---|---|
| Line / function coverage (`lcov`) | Previously measured **92.4%** lines / **100.0%** functions (see `COVERAGE_REPORT.md`), but that predates this session's 3 new features. Re-measuring across 18 of the test files surfaced a `lcov` multi-translation-unit aggregation issue specific to header-only libraries (confirmed via direct single-binary `gcov` spot-check: `try_copy_on_write_block` genuinely shows "called 4 returned 100%" when analyzed in isolation, but the same lines read as 0 hits in `lcov`'s merged report across all 18 binaries) — the aggregate number needs a corrected measurement methodology before being cited as authoritative again. Function-level coverage of the new code is independently confirmed via the passing test suites below regardless. |
| Static analysis (`cppcheck` + `clang-tidy`, run manually) | 31 → 12 findings after a deliberate cleanup pass; all 12 remaining are either ABI-pinned enum sizes or explicitly reviewed-and-accepted design decisions (documented, not oversights) — see `STATIC_ANALYSIS_REPORT.md` |
| ABI stability gate | `test_abi_stability.cpp` pins enum values, struct field types, and size ceilings with `static_assert` — verified to actually catch a deliberately-introduced breaking change, not just pass trivially |
| Extended fuzzing (libFuzzer) | 2.3M+ cumulative executions across sessions, coverage plateaued at 656 edges, zero crashes — see `fuzz/` and `ADVERSARIAL_TESTING_REPORT.md` |
| Valgrind memcheck | 0 leaks, 0 errors on the property-based fuzz harness |
| Adversarial testing (multiple rounds) | Found and fixed 3 real bugs; found and documented one significant operational risk (see below); confirmed several documented limitations empirically. Full reports: `ADVERSARIAL_TESTING_REPORT.md` |
| `pip install` packaging | Verified end-to-end twice: `pip install -e .` and a real sdist installed in a second, fully isolated clean venv. Full report: `PACKAGING.md` — **note: publish under `hexcore-llm`, not `hexcore`, which is already taken on PyPI by an unrelated project** |
| `hexcore.host` Python bindings | pybind11 module, 13 pytest tests passing (verified against a real installed package, not just the source tree) |
| API documentation (Doxygen, `doxygen Doxyfile`, run manually) | 79 generated HTML pages, 0 warnings (re-run after the README rewrite) |
| Dependency security scan (manual) | `pip-audit`: no known vulnerabilities across 29 resolved components (including torch's transitive tree); SBOM at `sbom/hexcore-sbom.cyclonedx.json` — see `SECURITY.md` |
| CI | `.github/workflows/ci.yml` only builds and tests C++ — every compile uses `-Wall -Wextra -Werror`: `host-tests` (GCC / Clang / macOS matrix, plus ThreadSanitizer runs), `fuzz-smoke-test` (libFuzzer), `valgrind-leak-check`, `sanitizer-tests` (ASan+UBSan, Python bindings), and a disabled GPU job. No secrets, read-only token permissions. The compile commands were re-run locally after the last change; the macOS leg has not been observed green |

### ⚠️ The OOM-killer danger zone (read this before sizing `num_phys_blocks`)

A dedicated stress-testing pass found that requesting a
`num_phys_blocks` value that's large-but-not-absurd relative to
*actually available* system memory can cause Linux's memory overcommit
to let the allocation "succeed," then have the kernel's OOM killer
**SIGKILL the whole process** during zero-initialization — bypassing
C++ exception handling entirely. A genuinely oversized request (e.g.
`INT32_MAX`) throws a clean `std::bad_alloc` as expected; the danger
zone is the *middle* ground, empirically mapped in one ~3.8GB-available
test environment: 500M blocks succeeds, 1B blocks got OOM-killed
(kernel-log-confirmed), 1.5B+ throws cleanly.

**Mitigation exists and is opt-in** (does not change `PagedKVCache`'s
constructor signature or behavior at all):

```cpp
try {
    hexcore::host::verify_safe_to_allocate(num_phys_blocks); // throws HexcoreOOMException early if unsafe
} catch (const hexcore::host::HexcoreOOMException& e) {
    // handle cleanly -- the process never reaches the danger zone
}
hexcore::host::PagedKVCache cache(config, num_phys_blocks);
```

Verified end-to-end: the exact value that caused an OOM-kill is now
caught before construction, and the process is confirmed fully healthy
for normal use immediately afterward. Full detail, the measured
danger-zone table, and further (not-yet-implemented) mitigation
options: `ADVERSARIAL_TESTING_REPORT.md`'s "Session 3" section.

### Adversarial stress testing (multiple rounds, see `ADVERSARIAL_TESTING_REPORT.md`)

- Extended libFuzzer sessions: 2.3M+ cumulative executions, zero crashes.
- 16-real-thread concurrency stress (8 independent SPSC pairs racing
  on separate small-capacity ring buffers): 1.2M operations, zero
  races under ThreadSanitizer, zero cross-pair contamination.
- 24-check adversarial boundary battery: extreme/negative `SeqId` and
  `BlockId` values, double-free, use-after-free, malformed
  `head_dim`/`group_size` combinations, 10,000-cycle rapid churn — all
  correctly rejected, zero crashes.
- `share_block()`'s unbounded-growth behavior under repeated
  same-pair calls: documented directly on the method (project owner's
  explicit decision: document, don't change behavior).
- **`PagedKVCache`'s thread-safety contract, previously undocumented,
  now stated explicitly AND empirically proven**: `test_concurrent_misuse.cpp`
  deliberately drives two real threads against one shared instance
  with zero synchronization; under ThreadSanitizer this reliably
  reports a real data race, confirming (not just asserting) that
  external synchronization is required for concurrent access.
- **Combinatorial testing of the three newest features together**
  (LRU eviction + copy-on-write + admission watermark, previously only
  tested in isolation): 85,047 checks across a 20,000-iteration
  randomized combined fuzzer plus 11 targeted adversarial scenarios
  (revive-then-COW chains, off-by-one block IDs through COW, 5,000
  repeated no-op COW calls, watermark division edge cases). Zero
  failures; re-verified at 5x scale (405,047 checks) and across 5
  different random seeds. See `ADVERSARIAL_TESTING_REPORT.md`'s
  "Session 4".

## What's NOT verified (exists as code, never compiled/run against real hardware)

| Component | Why not verified | What to do before trusting it |
|---|---|---|
| `src/cuda/*.cu` kernels (the actual attention math) | **Verified on one T4 (sm_75), including the quantizer (a bug found by the deep run was fixed and re-verified: 24/24 stages passed)**: `test_attention_numerics` passed (85 checks in the latest run, max abs error ≈1e-3 vs a CPU reference, including 8192-token contexts with up to 128 splits), `memcheck` 0 errors, `racecheck` 0 hazards (racecheck/memcheck ran a 1024-token version of the long-context test, splits up to 64), `test_layout_cross_check` agreed on 6 configurations. **Measured performance is poor** (decode, 8k context, 8 KV heads; see the split-K row below). **Not covered:** any GPU other than a T4 (so sm_80+/Hopper code paths -- real async copies, the TMA success path -- are untested), `block_size` above 64 (the fuzz covers 4-64), `head_dim` other than 128 (rejected by design), sanitizer runs on long contexts (they use <= 256 tokens), multi-GPU, and end-to-end model quality of INT4/INT2 (the quantizer is verified to round-trip within half a quantization step, but perplexity/accuracy on a real model was never measured) | Re-run `tests/cuda/test_attention_numerics.cu` on other GPUs/configs; build command is in the "Building" section below |
| `include/hexcore/cuda/persistent_kernel.cuh` (checkpoint-and-yield decode kernel) | **Not a working kernel: a design sketch.** It compiles (with unused-parameter warnings) but its loop body contains only comments, no attention math, and nothing includes it. There is nothing to test yet | Either implement the body and wire it to a launcher, or delete the file. Do not rely on it |
| `tests/cuda/test_layout_cross_check.cu` | Same | `ctest -R cuda_host_layout_cross_check` |
| `tests/test_phase_2_2.cpp` (original correctness suite) | Same | `ctest -R phase_2_2_correctness` |
| `hexcore/cuda/torch_ext.cpp` (PyTorch bindings) | **Verified on a Colab T4** (Python 3.13, CUDA 13.0): builds, imports, and `tests/python/test_torch_ext_cuda.py` passes 4/4 (FP16 decode vs a PyTorch reference, permuted and partial `seq_indices`, rejection of bad inputs). Only the FP16 path is tested through Python; INT4/INT2 and split-K are not exposed/tested there | Run `python3 tools/full_check.py --only torch-ext` on your GPU |
| `benchmarks/cuda/bench_paged_attention.cu` | Same | See `benchmarks/README.md` |
| Hopper (sm_90) TMA path | Flagged as unwired even in the original code | Not started |
| `.github/workflows/ci.yml`'s `cuda-tests` job | No GPU runner available | Disabled (`if: false`) until provisioned and verified |
| Decode-kernel parallelism | **Default path** (no workspace): one CTA per (sequence, KV-head) walks the whole context serially. **Split-K (opt-in, `split_workspace` in `PagedAttentionDecodeParams`)** cuts the context across CTAs. **Measured on Colab T4s over three sessions (single process, 20 iterations each; the same single-CTA case ran 5.6, 8.7 and 9.7 ms, so treat differences below ~1.5× as noise):** batch 1: single-CTA 3.5-5.9 GB/s vs split-K (auto S=20) 25-39 GB/s, i.e. roughly **4-11× faster** (6.5× and 11.2× in the two paired runs); batch 8: 33-42 → 51-52 GB/s (1.2-1.6×, S=3); batch 32: auto picks S=1, identical path (53 GB/s). **Reading:** split-K fixes under-occupancy at small batch, but the kernel plateaus at ~50 GB/s (~16% of peak) even when the GPU is full (batch 32), so the remaining bottleneck is per-CTA efficiency (per-token shared-memory softmax updates, synchronous copies on sm_75), not parallelism. Long-context correctness of the split path is covered (8192 tokens, S = 1/27(auto)/20/64/128, all three precisions, max error identical to the single-CTA path). The PyTorch extension (`hexcore/cuda/torch_ext.cpp`) does not pass a workspace and therefore still uses the slow default path |

**Practical implication:** if you're evaluating HexCore, assume the GPU
kernels are an unverified first draft, even though the code looks
complete. The CPU-side scaffolding around them (allocator, layout
safety checks, Python bindings, CI, static analysis, coverage,
adversarial/stress testing, and now an OOM-safety mitigation) is
solid; the core attention math is not yet proven correct on real
hardware.

## Repository layout

```
include/hexcore/cuda/     -- GPU kernel headers (layout math, attention kernel interface,
                              persistent_kernel.cuh -- design sketch only, no attention math, unused)
include/hexcore/host/     -- CPU allocator headers (no CUDA dependency, zero third-party deps):
                              kv_cache_config.hpp        -- layout math (bytes/block, etc.)
                              paged_kv_cache.hpp          -- the allocator itself, incl. the opt-in
                                                              OOM-safety preflight check
                              exceptions.hpp              -- HexcoreOOMException, HexcoreInvalidBlockException, try_* status codes
                              metrics.hpp                  -- MetricsCollector (hit rate, active blocks, alloc latency)
                              prometheus_exporter.hpp      -- HTTP metrics endpoint (Prometheus text format)
                              speculative_prefetch.hpp     -- lock-free ring buffer + predictive prefetch allocator
                              fault_tolerance.hpp          -- canary/checksum corruption detection + sequence migration
src/cuda/                 -- GPU kernel implementations (unverified)
tests/host/                -- 21 CPU-only test files (run anywhere, no GPU needed)
tests/cuda/                -- GPU-dependent tests (need CUDA toolkit + GPU; numerics test passed on a T4; see results/)
benchmarks/host/           -- CPU allocator microbenchmarks (real numbers in benchmarks/README.md)
benchmarks/cuda/           -- GPU kernel benchmark harness (unverified)
hexcore/                    -- The pip-installable Python package (host verified, cuda unverified)
tests/python/               -- pytest suite for hexcore.host (13/13 passing, verified against a REAL pip install)
sbom/                       -- CycloneDX SBOM for Python dependencies
docs/api/                   -- Generated Doxygen API reference (`doxygen Doxyfile` to regenerate)
.github/workflows/          -- ci.yml: C++ build (-Wall -Wextra -Werror) + unit/sanitizer/fuzz tests
```

### Error handling: two APIs, your choice

`PagedKVCache` never crashes on OOM or a bad `block_id` — every failure
path either throws a typed exception or returns a status code,
depending which method you call:

```cpp
// Throwing API (default) -- catch by specific type or by the common base:
try {
    cache.grow_sequence_or_throw(seq_id, new_len);
} catch (const hexcore::host::HexcoreOOMException& e) {
    // preempt/evict and retry
}

// noexcept status-code API -- for hot loops / code that can't use exceptions:
auto status = cache.try_grow_sequence(seq_id, new_len);
if (status == hexcore::host::HexcoreStatus::kOutOfMemory) { /* ... */ }
```

### Observability

Attach a `MetricsCollector` (optional, `nullptr` by default, zero
overhead when absent) to get live cache hit rate, active block count,
and allocation latency stats, thread-safe via atomics — and optionally
expose them over HTTP in Prometheus format:

```cpp
hexcore::host::MetricsCollector metrics;
hexcore::host::PagedKVCache cache(config, num_phys_blocks, &metrics);
// ... use cache normally ...

hexcore::host::PrometheusExporter exporter(metrics, /*port=*/9464);
exporter.start();
// GET http://localhost:9464/metrics -- standard Prometheus text format,
// scrapeable directly, or via any OpenTelemetry Collector with a
// prometheus receiver.
```

## Building

### Host-only pieces (no GPU required)

```bash
# Any single test file:
g++ -std=c++20 -Wall -Wextra -Werror -pedantic -Iinclude tests/host/test_paged_kv_cache.cpp -o t && ./t

# The host suite under ASan+UBSan (skips the one genuinely racy demo, see above):
for f in tests/host/test_*.cpp; do
  case "$f" in *test_adversarial_contract_violation*) continue;; esac
  g++ -std=c++20 -Wall -Wextra -Werror -pedantic -fsanitize=address,undefined \
    -O1 -Iinclude -pthread "$f" -o "/tmp/$(basename "$f" .cpp)"
  "/tmp/$(basename "$f" .cpp)"
done

pip install .  # once published: pip install hexcore-llm (see PACKAGING.md
                # for why not bare "hexcore" -- that name is already taken)
cd /tmp && python -m pytest /path/to/hexcore_phase22/tests/python  # run from elsewhere so pytest
                                                                     # doesn't shadow the installed
                                                                     # package with the local source dir
```

### Everything in one command

```bash
python3 tools/full_check.py                # every stage this machine can run, one PASS/FAIL/SKIP table
python3 tools/full_check.py --require-gpu  # GPU stages that cannot run count as FAILURES
python3 tools/full_check.py --list
python3 tools/full_check.py --deep --require-gpu   # the HARD run (~1.5-3 h): see below
```
Stages: host tests under ASan+UBSan, deliberate-race demos, ThreadSanitizer, Clang, CMake host-only
`ctest`, Python bindings, then (with `nvcc` + a GPU) GPU numerics, `compute-sanitizer` memcheck and
racecheck, layout cross-check, CMake+CUDA `ctest`, GPU benchmark, and the PyTorch extension. `SKIP`
means *not verified*, never *passed*.

**Hard tests** (added after the first Colab runs; a light dose by default, full dose with `--deep`):
a randomized differential GPU fuzz (`tests/cuda/test_attention_fuzz.cu`: random precision, quant group
1-32, block size 4-64, GQA 1-16, layers, active subsets, `-1` tails, poisoned memory, split counts,
zero-range vectors; decode + prefill vs a CPU reference, bitwise determinism, quantizer round-trip) and
fixed stress scenarios (8 concurrent streams, 512 sequence slots, 64k-token context, extreme/degenerate
numerics, NaN blast radius, ~25 illegal-parameter rejections), run plain and under `compute-sanitizer`, plus a
timed soak; on the host: repeated TSan/ASan runs to hunt flakiness, full-length property fuzz, libFuzzer,
valgrind. The GPU harness itself is checked on a CPU mock (`tools/mock_cuda/`, stage `mock-harness`): it must
pass against a correct mock and **fail on each of 9 deliberately injected kernel bugs** (9/9 detected).
**Status: the first deep Colab run found a real bug with it** (the INT4/INT2 *quantizer* packed wrong codes;
see CHANGELOG: KV data quantized by versions before the fix is wrong and must be re-quantized). After the fix
the second deep run passed all 24 stages on a T4 (quantizer 1458 checks, fuzz 2640, soak 10,518, stress 383,
sanitizers clean). Earlier GPU results for INT4/INT2 had only shown that attention/dequantization agree with a
CPU decode of the same bytes; they could not detect a wrong quantizer. Limits of the sanitizer runs: they use
small contexts (<= 256 tokens; the 8192-token fuzz and the 64k stress run without a sanitizer). A ready-made Colab notebook for the GPU stages is provided
alongside this repository's releases (`hexcore_colab_full_check.ipynb`).

### Host-only with CMake (no CUDA needed)

```bash
cmake -S . -B build -DHEXCORE_BUILD_CUDA=OFF && cmake --build build -j
ctest --test-dir build --output-on-failure      # all 21 host tests
```

### Full project (requires CUDA toolkit + GPU)

```bash
# choose your GPU's architecture: T4=75, A100=80, L4/RTX 40xx=89, H100=90
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j
ctest --test-dir build --output-on-failure

# GPU numerics + guard test on its own (T4 = sm_75; use your device's arch):
nvcc -std=c++17 -O2 -arch=sm_75 -Iinclude tests/cuda/test_attention_numerics.cu \
     src/cuda/paged_attention_kernel.cu src/cuda/quant_layout.cu \
     -L/usr/local/cuda/lib64/stubs -lcuda -o t_attn && ./t_attn
```

## Further reading

| Document | Covers |
|---|---|
| `CHANGELOG.md` | Every dated change, session by session |
| `VERSIONING.md` | What counts as a breaking change, and the honest CUDA-support caveat on version numbers |
| `SECURITY.md` | C++ robustness notes, dependency scanning (`pip-audit`) and SBOM (Python-side, manual), secrets handling, exporter exposure |
| `ADVERSARIAL_TESTING_REPORT.md` | Every adversarial/stress-testing round, including the OOM-killer danger zone |
| `STATIC_ANALYSIS_REPORT.md` | cppcheck/clang-tidy findings, what was fixed vs. deliberately accepted and why |
| `COVERAGE_REPORT.md` | Line/function coverage numbers and what's still uncovered |
| `ARCHIVAL_RECORD.md` + `CHECKSUMS.sha256` | Exact toolchain versions this was verified against, and file-integrity checksums |
| `PACKAGING.md` | The real, verified `pip install` story |
| `benchmarks/README.md` | CPU-side performance numbers |

## License

Licensed under the [Apache License, Version 2.0](LICENSE) — the same
license used by TensorFlow, PyTorch, and Kubernetes, chosen
specifically because it includes an explicit patent grant (Section 3),
which is what lets companies adopt the code without individually
negotiating patent risk. Copyright © 2026 Rasuljanov Muhammadali. See
[NOTICE](NOTICE) for the required attribution notice.
