# Changelog

All notable changes to this project are documented here. Format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versioning follows [Semantic Versioning](https://semver.org/) — see
`VERSIONING.md` for what that means specifically for this project's
mixed C++/Python/CUDA surface.

## [Unreleased]

## [1.0.0] - 2026-12-08 -- first public release: security hardening, T4-verified CUDA

### Removed
- **All AI automation**: `agents/` (`evolver.py`, `promoter.py`, `common.py`, README),
  `tests/test_agents.py`, `.github/workflows/autonomous_pipeline.yml`, `requirements.txt`
  and `.env.example` (both existed only for the agents), and the agent-log entries in
  `.gitignore`. The project no longer opens automatic PRs, edits its own code, or posts
  to X/LinkedIn. Earlier CHANGELOG entries that mention these files are kept as history.
  If you ever configured them, delete the `GROQ_API_KEY`, `X_*` and `LINKEDIN_*`
  repository secrets and revoke the tokens (see `SECURITY.md`).
- **CI trimmed to build + test**: removed the `api-docs`, `static-analysis` and
  `dependency-audit` jobs and the weekly `schedule` trigger. Run Doxygen, cppcheck/clang-tidy
  and `pip-audit` manually. Every remaining compile step now uses `-Wall -Wextra -Werror`
  (fuzz, valgrind, sanitizer and benchmark steps previously did not).
- CI has workflow-level `permissions: contents: read` and uses no secrets.

### Changed
- **CMake**: new option `HEXCORE_BUILD_CUDA` (default ON; OFF = host-only build with no CUDA toolkit);
  default GPU architectures now include 75 (T4) -- the old default `80 89 90` produced no code a T4 could run;
  all 21 host tests are registered with ctest (11 were not), each built with `-Wall -Wextra -Werror`;
  `test_attention_numerics` registered as a CUDA ctest. The host-only configuration was run locally
  (21/21 pass). The CUDA configuration was then configured and built on a Colab T4 (CUDA 13.0): all targets built except
  the benchmark link error fixed below; see the "Fixed" sections.
- `torch_ext.cpp`: the documented shape of `q`/`out` was wrong (`[num_active_seqs, ...]`); the kernel indexes
  them by sequence slot. Added shape/row-count checks so a mismatched `seq_indices` can no longer read out of
  bounds. Built and tested on a Colab T4 (4/4 tests pass).
- README repositioned as "Ultra-lightweight, zero-dependency Paged & Quantized
  (FP16/INT4/INT2) KV-Cache Engine in C++/CUDA"; stale counts and CI description corrected.
- `PrometheusExporter` now binds to `127.0.0.1` by default (was all interfaces).
  Pass `"0.0.0.0"` as the new 4th constructor argument to restore the old behavior.

### Verified (second DEEP Colab run on a Tesla T4: 24 passed, 0 failed, 0 skipped)
- The quantizer fix works on real hardware: `cuda-quantizer` 486 combinations / 1458 checks, 0 failures
  (memcheck and racecheck clean); `cuda-fuzz` 400 random cases / 2640 checks and a 10-minute soak
  (1579 cases / 10,518 checks) with 0 failures; `cuda-stress` 383 checks; fuzz under memcheck (30 cases) and
  racecheck (20 cases) clean; CMake+CUDA `ctest` 27/27 (including `cuda_quantize_roundtrip`,
  `cuda_attention_fuzz`, `cuda_attention_stress`); host: 15x flaky-hunt, 3 x 200,000-op fuzz + 100,000 under
  ASan, libFuzzer 1,033,333 executions, valgrind 12 tests, all clean. Evidence:
  `tests/cuda/results/colab_t4_2026-12-05/`.
- Measured (informational): decode at 8k context, batch 1: split-K auto (S=20) 0.73 ms vs 9.0 ms single-CTA
  (12x; across sessions 6.5-12x, single-CTA baseline varies 5.6-9.7 ms); batch 32: unchanged, ~53 GB/s
  (~16% of the T4's peak). INT4 is not faster than FP16 yet (batch 32 x 2048: 5.06 ms vs 5.25 ms per layer
  launch): the kernel is latency/compute-bound, so INT4 currently buys memory capacity, not speed.

### Fixed (found by the first DEEP Colab run: 15 passed, 7 failed, 1 skipped)
- **CRITICAL -- INT4/INT2 quantizer produced wrong codes** (`src/cuda/quant_layout.cu`). The randomized GPU
  fuzz's round-trip check showed the decoded value was usually a different element's code (first bad element
  was always #1; 12/12 quantized fuzz cases and every quantized stress case failed; FP16 never did). Root
  causes: `__shfl_sync(0xFFFFFFFF, ...)` inside `if ((lane & 1) == 0)` (full-warp mask in a divergent branch:
  undefined behaviour, odd elements received their even neighbour's code), a full-warp mask in a block smaller
  than a warp (group_size < 32), and, for INT4 g1 / INT2 g1,g2, several blocks writing the same byte. The
  attention tests could not see it because they compare the kernel with a CPU decode of the *same packed
  bytes*, so **every earlier "INT4/INT2 verified" statement validated the dequantization/attention path only,
  not the quantizer; KV data quantized with earlier versions is wrong and must be re-quantized.** The kernel
  now uses one block (4 full warps) per vector, all shuffles executed by all lanes, one writer per byte.
  Modelled with exact shuffle semantics on the CPU (126 head_dim/group/precision/data combinations all within
  half a quantization step; the old behaviour reproduces the T4 symptom), compiled for sm_75/sm_80; **the fix
  itself had not been run on a GPU at that point (verified afterwards, see the next section)**. New direct test: `tests/cuda/test_quantize_roundtrip.cu`
  (round-trip vs the original input, GPU dequantize == CPU decode, independence from stale output memory,
  determinism, constant groups exact), registered in CMake, stage `cuda-quantizer`; on the CPU mock it passes
  clean (486 combinations) and fails on each injected quantizer bug including the original one.
- `ctest`: `host_speculative_prefetch_tsan` failed in 0.01 s when ThreadSanitizer itself could not start
  (environment ASLR, random per run). It now runs through `cmake/run_tsan.sh`, which retries, then retries with
  ASLR disabled, and otherwise exits 77 = SKIPPED (never passed).
- Mock CUDA (`tools/mock_cuda`): defines `cudaGetDeviceProperties` for CUDA 13 headers (the `mock-harness` stage
  was SKIPPED on Colab because of this). Driver logs keep the head and the tail of long outputs.
- Deep-run results that passed: host-flaky-hunt (15 repetitions each, TSan + ASan), host-fuzz-deep (3 seeds x
  200,000 ops + 100,000 ops under ASan), libFuzzer 1,061,079 executions without a crash, valgrind 12 tests with
  0 errors / 0 leaks, `compute-sanitizer` memcheck 0 errors and racecheck 0 hazards on the fuzz, 17 Python tests.
  Evidence: `tests/cuda/results/colab_t4_2026-12-03/`.

### Added (hard tests)
- `tests/cuda/test_attention_fuzz.cu`: randomized differential fuzz + stress for the CUDA kernels (see README).
  Registered in CMake (`cuda_attention_fuzz`, `cuda_attention_stress`). Harness verified against a CPU mock
  (`tools/mock_cuda/mock_cuda.cpp`, ASan/UBSan clean, 150 cases / 996 checks and `--stress` 383 checks pass;
  9/9 injected kernel bugs are detected; failing cases replay with `--seed S --only-case K`).
  Run on a T4: it found the quantizer bug (above); after the fix it passes (see "Verified").
- `tools/full_check.py --deep` and new stages: `mock-harness`, `host-flaky-hunt`, `host-fuzz-deep`,
  `host-libfuzzer`, `host-valgrind`, `cuda-fuzz`, `cuda-stress`, `cuda-fuzz-memcheck`, `cuda-fuzz-racecheck`,
  `cuda-soak`. Local results: mock-harness PASS (9/9 bugs detected), flaky-hunt PASS, libFuzzer 524k executions
  without a crash, valgrind 8 tests with 0 errors/0 leaks.

### Added
- `tools/full_check.py`: one command that runs every verification stage (host ASan/UBSan, deliberate-race
  demos, TSan, Clang, CMake host-only ctest, Python bindings, and with a GPU: numerics, memcheck, racecheck,
  layout cross-check, CMake+CUDA ctest, GPU benchmark, PyTorch extension) and prints a PASS/FAIL/SKIP table
  (SKIP = not verified). The host stages were run locally: all pass.
- `tests/python/test_torch_ext_cuda.py`: FP16 correctness test of the PyTorch extension against a plain
  PyTorch reference, plus input-rejection tests (skipped without a GPU; `HEXCORE_REQUIRE_CUDA_EXT=1` makes
  skips fail). 4/4 pass on a Colab T4 (Python 3.13, CUDA 13.0, torch built-in).
- CI job `cmake-host`: CMake host-only build (`-Wall -Wextra -Werror`) + `ctest`.
- **Split-K ("flash-decoding") decode path, opt-in**: set `PagedAttentionDecodeParams::split_workspace`
  (size with `paged_attention_decode_workspace_bytes`) to cut long contexts across several CTAs plus a
  reduction kernel; `num_splits` = 0 auto / 1 force the old path / N request N;
  `paged_attention_decode_effective_splits()` reports what a launch will do. Default behavior is
  unchanged. Verified: CPU simulation of the exact range/partial/merge logic (160 cases incl.
  empty splits, max error 2.4e-7); device compile for sm_75/sm_80 (24 registers, no spills); on a
  Colab T4: 61/61 checks, memcheck 0 errors, racecheck 0 hazards (`tests/cuda/results/`). Measured
  at 8k context: batch 1 ~4-6x faster than the single-CTA path (25.4 vs 3.9-5.9 GB/s), batch 8 1.2x,
  batch 32 unchanged (auto selects 1 split); the kernel still plateaus near 50 GB/s (~16% of peak).
  Long-context correctness (`test_long_context`: 8192 tokens, S = 1/auto 27/20/64/128, FP16/INT4/INT2) and
  the layout cross-check (6 configs) then passed on a T4 (85 checks, 0 failures; memcheck/racecheck clean on a
  1024-token variant); the paired benchmark showed 6.5x and 11.2x at batch 1 (single-CTA baseline varies
  3.5-5.9 GB/s between sessions).

### Fixed (found by the second Colab run: 11/13 stages passed)
- `test_phase_2_2`: `tma_descriptor_prep_no_crash` called `create_kv_arena_tensor_map` with `box_bytes=1536`, which
  can never work (CUDA limits every boxDim to 256); it only "passed" on pre-Hopper GPUs because the capability
  check used to come first. The test now uses 256 and a new check, `tma_descriptor_rejects_illegal_box_sizes`,
  asserts that illegal boxes (>256, not a multiple of 16, 0, negative, > bytes_per_block) return
  `cudaErrorInvalidValue` on every architecture.
- `bench_paged_attention`: configurations whose KV arena does not fit in GPU memory (batch 128, 32 layers = ~34 GB
  for FP16) aborted the whole benchmark with `out of memory` on a 15 GB T4; they are now reported as SKIPPED
  (including a failed `cudaMalloc`), two T4-sized configs were added, the output reports GB/s, and the label no
  longer says "decode-step" (one launch is ONE layer, not a whole model step).
- `tools/full_check.py`: the CMake+CUDA stage now also builds the TSan target, which `ctest` registers but
  `all` does not build (it was reported as "Not Run"). Evidence: `tests/cuda/results/colab_t4_2026-11-17/`.

### Fixed (found by the first full Colab run)
- `test_memory_safety_preflight`: the "INT32_MAX blocks throws bad_alloc" check depended on the machine's RAM
  (granted by Linux overcommit on a 12 GB VM, then OOM-killed after 12 s). It now runs under an `RLIMIT_AS`
  cap so the outcome is deterministic. (The library itself is unchanged: `PagedKVCache`'s constructor still
  does not call `verify_safe_to_allocate()`; call it yourself before large allocations.)
- `test_concurrent_misuse`: rewritten to take strict turns with relaxed atomics. TSan now detects the race
  30/30 (was 5/20 on one core), ASan/plain runs never fail (was 6/30 under ASan); a properly synchronized
  control stays silent. CI now asserts that TSan detects it.
- CMake: `bench_paged_attention` did not link `hexcore_cuda` (undefined `launch_paged_attention_decode`);
  this was already broken in the original CMakeLists and had never been built.
- `setup.py`: the PyTorch extension did not link `libcuda`, so importing it failed with `undefined symbol:
  cuTensorMapEncodeTiled`. It now links the CUDA driver stub at build time.
- `tools/full_check.py`: ThreadSanitizer start-up failures ("unexpected memory mapping") are retried and
  reported as SKIP/blocked instead of as code failures, failing outputs are always logged, and `cuda-bench`
  builds standalone (it no longer depends on the CMake stage). Note: the `-1` block-id truncation guard is applied per split on this path.

### Security / robustness fixes
- Exporter: 2 s send/receive timeouts (one idle TCP connection used to block every
  scrape forever), `MSG_NOSIGNAL` (peer reset could raise SIGPIPE), invalid
  `bind_address` rejected synchronously; fixed a pre-existing data race on `listen_fd_`
  between `stop()` and the accept thread (found with ThreadSanitizer; `stop()` now joins
  before closing, and the accept loop uses `poll()` so shutdown also works on macOS). Test: `tests/host/test_prometheus_hardening.cpp`
  (fails 4 of 7 checks against the previous exporter).
- CUDA kernels (Colab T4 / sm_75: `test_attention_numerics` passed, memcheck 0 errors, racecheck 0 hazards; see `tests/cuda/results/`; other architectures/configs not yet run): token count
  clamped to the block-table row, `-1` block sentinel never turned into an arena offset,
  launcher validates layout fields/pointers/scale/shared-memory against the device limit,
  TMA box limit corrected to 256. GPU test: `tests/cuda/test_attention_numerics.cu`.

### Added
- **Session 4: thread-safety documentation + proof, and combinatorial
  interaction testing of the three newest features** (see
  `ADVERSARIAL_TESTING_REPORT.md`'s "Session 4"):
  - `PagedKVCache` had no documented thread-safety contract anywhere.
    Added an explicit one to the class doc comment
    (`paged_kv_cache.hpp`: NOT thread-safe, external synchronization
    required for concurrent access) and **proved it empirically**
    rather than just asserting it: `tests/host/test_concurrent_misuse.cpp`
    deliberately drives two real threads against one shared instance
    with zero synchronization, and reliably triggers a real
    ThreadSanitizer-detected data race. Also documented in `SECURITY.md`
    as a caller-responsibility security note (shared-instance misuse
    without a mutex is a memory-corruption risk, not just an
    incorrect-result risk).
  - `tests/host/test_combinatorial_stress.cpp`: the three features
    added in the prior session (LRU eviction, copy-on-write, admission
    watermark) were previously only tested in isolation. This file
    enables all three together and specifically targets the seams
    between them (revive-then-COW chains, multi-sharer COW chains,
    watermark accuracy during combined churn) plus an
    invariant-checked-every-iteration 20,000-op randomized combined
    fuzzer. **85,047 checks, zero failures**; re-verified at 5x scale
    (100,000 iterations, 405,047 checks) and across 5 different random
    seeds. 0 Valgrind leaks across 180,211+ allocations.
  - Both new test files added to CI (`.github/workflows/ci.yml`),
    including a dedicated ThreadSanitizer job for
    `test_concurrent_misuse` (expected to report a race -- that's the
    correct, passing outcome for this demonstrative test, matching
    the existing `test_adversarial_contract_violation.cpp` pattern).
  - Full 20-file regression re-verified on both GCC 13 and Clang 18
    under `-Wall -Wextra -Werror -pedantic` + ASan/UBSan; ABI
    stability gate re-confirmed unaffected.
  - Reviewed `LICENSE` (Apache 2.0, pre-existing, 201 lines) and
    `NOTICE` for accuracy -- both confirmed correct and left unchanged;
    a license's legal text isn't something to editorially rewrite.

- **Three new opt-in core allocator features** (all default-disabled,
  zero behavior change for existing callers; ABI gate re-verified
  passing after each):
  - **LRU eviction** (`KVCacheConfig::enable_lru_eviction`, default
    `false`): recently-freed blocks are kept in an LRU-ordered
    evictable pool instead of immediately returning to the plain free
    list. `share_block()` can now "revive" a block still in that pool
    (extending prefix-cache-style reuse beyond a single sequence's
    lifetime) instead of throwing; `allocate_block()` reclaims the
    least-recently-freed block once the true free list is exhausted.
    `num_free_blocks()` now correctly counts evictable capacity;
    new `num_evictable_blocks()` accessor; new
    `MetricsCollector::block_eviction_count()` /
    `PrometheusExporter`'s `hexcore_block_evictions_total`. Verified:
    15-check test suite including an explicit LRU-*ordering*
    correctness check (not just "some block got reclaimed"), 0 Valgrind
    leaks, 0 new static-analysis findings.
  - **Copy-on-write** (`copy_on_write_block()` / noexcept
    `try_copy_on_write_block()`): bookkeeping half of COW for blocks
    shared via `share_block()` (prefix-cache sharing, beam-search-style
    forking) -- returns the same `BlockId` if the caller is the sole
    owner (safe to write in place), or allocates+splices a new block
    at the same logical position if shared. Caller still owns the
    actual KV-data copy (HexCore only ever managed block-ID
    bookkeeping, never data memory -- see `paged_kv_cache.hpp`'s file
    header). **Fixed a real `throwInNoexceptFunction` defect found by
    cppcheck during this session**, not just written and assumed
    correct: `try_copy_on_write_block()` is `noexcept` but called the
    (non-`noexcept`) `allocate_block()` -- wrapped in `try/catch` as
    defense-in-depth against a future change to `allocate_block()`
    silently turning this into a `std::terminate()` landmine. Verified:
    21-check test suite (including two tests that caught real bugs in
    the TEST'S OWN setup during writing, not the implementation --
    documented in the test file), 0 Valgrind leaks.
  - **Admission watermark** (`KVCacheConfig::admission_watermark_fraction`,
    default `0.0` = disabled; `has_admission_headroom()`): advisory
    signal for a scheduler deciding whether to admit a *new* sequence
    -- deliberately does NOT block `grow_sequence()` on an
    already-running sequence (refusing in-flight work would be worse
    than the thrashing this exists to prevent). Config validates the
    fraction is in `[0.0, 1.0)`, with an error message that
    specifically calls out the "meant 5%, wrote 5.0" mixup. Verified:
    20-check test suite including the threshold-crossing boundary and
    interaction with LRU eviction's evictable pool.
- `tests/host/test_lru_eviction.cpp`, `test_copy_on_write.cpp`,
  `test_admission_watermark.cpp` added to CI (`.github/workflows/ci.yml`).
- Attempted to re-measure `COVERAGE_REPORT.md`'s numbers against the
  new 18-file test suite; found an `lcov` multi-translation-unit
  aggregation issue specific to header-only libraries (confirmed via
  direct single-binary `gcov` spot-check that the new code IS
  genuinely exercised, despite `lcov`'s merged report showing 0 hits
  for the same lines). Documented honestly in `COVERAGE_REPORT.md`
  and `README.md` rather than citing a stale or a
  methodology-corrupted percentage; coverage numbers need
  re-generation with a corrected approach before being cited as
  authoritative again.

- **README.md rewritten from scratch** to reflect actual current state
  — the previous version was the original "Phase 2.2" draft, stale
  since (it said "65 unit tests" when there are now 15 host test
  files with hundreds of checks; didn't mention `agents/`, the
  Prometheus exporter, coverage/static-analysis numbers, the ABI gate,
  or the OOM-killer finding/mitigation at all). New version covers
  every verified capability with the same honest "what's real / what's
  NOT verified" structure the original established, updated with
  accurate current numbers and a "Further reading" index into every
  `*_REPORT.md` file.
- **SECURITY.md rewritten/expanded** — the previous version covered
  Python dependency scanning (`pip-audit`/SBOM) only, and had gone
  stale (claimed Dependabot/scheduled scanning "not yet added" when
  both now exist). New version adds a proper C++ memory-safety/
  robustness summary section (pointing to
  `ADVERSARIAL_TESTING_REPORT.md`/`STATIC_ANALYSIS_REPORT.md` rather
  than duplicating them), explicitly calls out the OOM-killer
  danger-zone finding as a resource-exhaustion/DoS-class security
  concern with its mitigation, and adds a secrets-handling section
  covering `.gitignore`/GitHub Secrets practice (motivated by a real
  near-miss earlier in this project's history — a live API key shared
  in conversation with instructions to hardcode it into source bound
  for a public GitHub push; declined, documented here as the
  established policy going forward).
- Confirmed `LICENSE` (Apache 2.0) was already present from the
  project's original upload — not authored in any of this session's
  work; noted here only because it was asked about directly.

- Real, opt-in mitigation for Session 3's OOM-killer danger-zone
  finding (see `ADVERSARIAL_TESTING_REPORT.md`): three new free
  functions in `paged_kv_cache.hpp` --
  `hexcore::host::check_available_memory()` (reads cgroup v2, cgroup
  v1, or `/proc/meminfo`, in that preference order, returning
  `checked=false` rather than erroring on platforms where none are
  readable), `estimated_bookkeeping_bytes(num_phys_blocks)` (pure,
  `constexpr`), and `verify_safe_to_allocate(num_phys_blocks,
  safety_margin = 0.8)` (throws a clean, catchable
  `HexcoreOOMException` if the estimated bookkeeping would exceed the
  safety margin of currently-available memory). **Deliberately NOT
  called automatically by `PagedKVCache`'s constructor** -- that
  constructor's signature and behavior are completely unchanged (see
  `VERSIONING.md` on breaking-change policy); this is purely additive,
  opt-in for callers who want it. Verified end-to-end: the exact
  `num_phys_blocks` value that got OOM-killed in Session 3 (1
  billion) is now caught by `verify_safe_to_allocate()` *before*
  construction, and the process remains fully healthy for normal use
  immediately afterward.
  - `tests/host/test_memory_safety_preflight.cpp`: new permanent
    regression test, verified clean across all 4 compiler/sanitizer
    combinations (GCC/Clang x with/without ASan). Also confirms this
    addition changed nothing about `PagedKVCache`'s own
    `std::bad_alloc` behavior for a truly absurd request.
  - Found and fixed a real portability bug while writing this test:
    GCC defines `__SANITIZE_ADDRESS__` when built with
    `-fsanitize=address`; Clang does not define that macro and only
    exposes the equivalent via `__has_feature(address_sanitizer)` --
    verified directly against both compilers, not assumed. A portable
    `HEXCORE_TEST_ASAN_BUILD` macro combining both checks was needed;
    the GCC-only version silently failed to skip an ASan-incompatible
    check under Clang specifically (ASan's default
    `allocator_may_return_null=0` aborts hard rather than allowing
    `std::bad_alloc` to propagate for a very large single allocation).

- Session 3 adversarial/stress testing pass (see
  `ADVERSARIAL_TESTING_REPORT.md`'s "Session 3" section for full
  detail):
  - Extended libFuzzer session: 1,136,599 executions, 0 crashes,
    coverage plateaued (matches prior sessions).
  - `tests/host/test_extreme_concurrency_stress.cpp`: 8 independent
    producer/consumer pairs (16 real `std::thread`s) racing
    simultaneously on 8 small-capacity `LockFreeRingBuffer`s, clean
    under ThreadSanitizer (1.2M operations, 0 races, 0 cross-pair
    contamination).
  - `tests/host/test_extreme_boundary_attacks.cpp`: 24-check battery
    of deliberately malformed/extreme inputs across the public API
    (`num_phys_blocks`, `SeqId`, `BlockId`, `head_dim`/`group_size`
    boundary values, double-free, 10k rapid-churn cycles) -- all
    correctly rejected, zero crashes.
  - **Critical finding, documented (not silently fixed) on
    `PagedKVCache`'s constructor**: for `num_phys_blocks` requests
    that are large-but-not-absurd relative to actual available system
    memory, Linux's memory overcommit can let the allocation
    "succeed" and then SIGKILL the process via the OOM killer during
    zero-initialization -- bypassing C++ exception handling entirely.
    Empirically mapped in a ~3.8GB-available sandbox: 500M blocks
    succeeds, 1B blocks gets OOM-killed (`dmesg`-confirmed), 1.5B+
    throws a clean `std::bad_alloc`. See the constructor's own doc
    comment and `ADVERSARIAL_TESTING_REPORT.md` for full detail and
    real (not-yet-implemented) mitigation options.
  - `share_block()` unbounded-growth finding documented directly on
    the method (project owner's explicit decision: document only, no
    behavior change) -- repeated calls for the same `(seq_id,
    block_id)` pair grow that sequence's block list without bound.
- CI (`.github/workflows/ci.yml`): upgraded host-tests build flags
  from `-Wall -Wextra` to `-Wall -Wextra -Werror -pedantic` (verified
  clean this session, previously not enforced in CI itself despite
  being verified locally); added the previously-CI-missing
  `test_abi_stability.cpp` and `test_adversarial_contract_violation.cpp`
  to the build/run steps; added the two new Session 3 test files,
  including a dedicated ThreadSanitizer job for the new concurrency
  stress test.
- `.gitignore`: added (did not previously exist) -- excludes `.env`,
  `logs/agent_activity.json`, build artifacts, and generated docs from
  ever being committed. Directly motivated by a near-miss this
  session: a real Groq API key was shared in conversation with
  instructions to hardcode it into source destined for a public
  GitHub push; declined, and this file is the actual missing
  safeguard against that class of mistake (secrets belong in GitHub
  Secrets / an untracked local `.env`, never in a committed file).

- Static-analysis cleanup, phase 1 (mechanical, zero-behavior-change):
  named 16 previously-bare magic-number literals across
  `fault_tolerance.hpp`, `kv_cache_config.hpp`, `metrics.hpp`,
  `prometheus_exporter.hpp`, and `speculative_prefetch.hpp`; replaced
  raw pointer arithmetic in the FNV-1a checksum with `std::span`
  (identical codegen, bounds-checked in debug); gave
  `MetricsCollector::ScopedTimer` explicit deleted move operators
  (prevents a real double-recording bug a defaulted move would
  introduce); removed a no-op `std::move()` on a trivially-copyable
  `KVCacheConfig`. clang-tidy findings across `include/hexcore/host/`:
  31 → 12 (all 12 remaining are ABI-pinned enum sizes or findings
  reviewed and explicitly accepted with documented rationale -- see
  `STATIC_ANALYSIS_REPORT.md`'s "Update 2"). Verified with zero
  regressions: full 12-file host suite green under
  `-Wall -Wextra -Werror -pedantic` + ASan/UBSan on both GCC 13 and
  Clang 18 after every single file change.
- Found and proved (not assumed) a new cppcheck false positive:
  `unusedStructMember` on a new `alignas()`-only-referenced constant;
  confirmed by deliberately deleting the constant and observing
  compilation fail at its two real use sites.

- Verified the full host test suite compiles clean under
  `-Wall -Wextra -Werror -pedantic` on both GCC 13 and Clang 18 (12
  files, 0 warnings/errors) -- this exact flag set was not previously
  tested in combination (only `-Wall -Wextra` and `-pedantic-errors`
  separately).
- `PagedKVCache::to_index(BlockId)`: centralized, `assert()`-guarded
  helper for the signed-`BlockId`-into-`std::vector` index conversion,
  replacing 7 scattered raw `refcount_[block_id]` sites. Driven by
  `-Wsign-conversion` findings under an extended strict-warning sweep;
  `BlockId` stays deliberately `int32_t` (not `size_t`) to preserve
  its `-1` "invalid/unused" sentinel value -- see the comment on
  `BlockId`'s definition in `paged_kv_cache.hpp` for the full
  rationale. See `STATIC_ANALYSIS_REPORT.md`'s session-2 update for
  the before/after finding counts and verification detail.

- `agents/` subsystem: two Groq-powered automation agents.
  - `agents/evolver.py`: audits the codebase (cppcheck, clang-tidy,
    ASan/UBSan test suite), requests minimal patches from Groq for
    findings, validates every candidate patch in a throwaway scratch
    copy (full test suite + the `test_abi_stability.cpp` ABI gate
    must pass), and opens a PR only for validated fixes. Report-only
    by default; never auto-merges.
  - `agents/promoter.py`: generates technical progress-update copy
    from real repo signals (CHANGELOG, coverage report, test counts --
    never fabricated numbers) via Groq, with a dry-run default and
    dedup logic so it doesn't post when nothing has changed.
  - `agents/common.py`: shared Groq client with exponential-backoff
    retry on `RateLimitError`, and structured JSON activity logging
    (`logs/agent_activity.json`).
  - `tests/test_agents.py`: 30 tests, fully offline/mocked, including
    two that construct a real ABI-breaking diff via `diff -u` and
    confirm the validation gate actually rejects it (not a
    tautological mock).
  - `.github/workflows/autonomous_pipeline.yml`: weekly evolver run,
    twice-weekly promoter run, both also triggerable manually via
    `workflow_dispatch` with an explicit dry-run/live choice.
  - `requirements.txt`, `.env.example`, `agents/README.md`.
- Note: the originally-specified Groq model names
  (`llama-3.1-70b-versatile`, `llama3-70b-8192`) have been retired by
  Groq; `agents/common.py` defaults to the current equivalent,
  `llama-3.3-70b-versatile`, overridable via `GROQ_MODEL`.
- `hexcore::host::PrometheusExporter` (`include/hexcore/host/prometheus_exporter.hpp`):
  header-only HTTP server exposing `MetricsCollector` in Prometheus
  text-exposition format. Verified with a real loopback-socket
  end-to-end test (`tests/host/test_prometheus_exporter.cpp`, 27
  checks) and manually against real `curl`.
- CI: multi-compiler test matrix (GCC + Clang on Linux, Clang on
  macOS) replacing the previous GCC-only Linux job.
- CI: `static-analysis` job running `cppcheck` and `clang-tidy` on
  every PR (see `STATIC_ANALYSIS_REPORT.md`).
- CI: `dependency-audit` job running `pip-audit` and checking the
  committed SBOM stays in sync, on a weekly schedule as well as every
  PR (see `SECURITY.md`).
- CI: `fuzz-smoke-test` job running a 60-second libFuzzer session on
  every PR.
- CI: `valgrind-leak-check` job running the property-based fuzz
  harness under Valgrind memcheck.
- `SECURITY.md`: dependency vulnerability scan results (`pip-audit`:
  no known vulnerabilities across 29 resolved components including
  torch's transitive tree) and `sbom/hexcore-sbom.cyclonedx.json`
  (CycloneDX SBOM).
- `STATIC_ANALYSIS_REPORT.md`: findings from Clang Static Analyzer (0
  bugs across all 10 host test compilation units), cppcheck (2
  style-only findings, both reviewed as non-issues), and clang-tidy
  (22 findings; actionable ones in the new
  `prometheus_exporter.hpp` fixed, pre-existing ones catalogued with
  recommendations rather than silently rewritten).
- `COVERAGE_REPORT.md`: line/function coverage measured with
  `lcov`/`gcov` — 92.4% lines, 100% functions across
  `include/hexcore/host/`, with an honest breakdown of what's
  uncovered and why (mostly defensive `catch(...)` blocks that no
  current code path throws into).
- `.github/dependabot.yml`: automatic weekly dependency-update PRs for
  both `pip` and `github-actions` ecosystems.

### Fixed
- `agents/evolver.py`: found (via a real flaky test failure, not
  inspection) that `test_fuzz_paged_kv_cache`'s 50k-op sanitizer run
  took ~70s standalone in this environment but was observed to exceed
  a 90s subprocess timeout under concurrent system load, causing
  `TestEvolverValidation` to fail intermittently. Raised the timeout
  to 180s in both `run_sanitizer_tests()` and `validate_patch()`.
  Re-ran the full `tests/test_agents.py` suite (30 tests) twice after
  the fix to confirm it was not a one-off pass.
- `clang-tidy`-flagged `cppcoreguidelines-special-member-functions` and
  `cppcoreguidelines-avoid-c-arrays` findings in the new
  `PrometheusExporter` (explicit deleted move ops with rationale;
  `std::array` instead of a raw C array).
- Two previously-untested error paths in `PrometheusExporter`
  (`start()` called while already running; `bind()` failing because
  the port is taken) — found by coverage analysis, now covered by
  dedicated test cases, raising that file's coverage from 82.7% to
  90.7%.

### Verified (re-confirmation of prior claims, not new work)
- Re-ran the full host test suite (9 files, 261 checks) under
  ASan+UBSan with both GCC and Clang: all pass.
- Re-ran the property-based fuzz harness under Valgrind memcheck: 0
  leaks, 0 errors.
- Re-ran an extended (~5 minute, ~1.92M execution) libFuzzer session
  with Clang: no crashes, coverage plateaued.
- Rebuilt the Python bindings from a real `pip install .` in a clean
  venv and from a real sdist tarball in a second clean venv (the
  actual "pip install from PyPI" code path): 13/13 Python tests pass
  in both.

### Known unresolved (see README.md and ADVERSARIAL_TESTING_REPORT.md)
- CUDA kernels (`src/cuda/*.cu`, `include/hexcore/cuda/*.cuh`) remain
  completely unverified on real GPU hardware. No amount of host-side
  hardening in this changelog closes that gap — it requires an actual
  CUDA toolkit + GPU runner, which this session did not have access
  to.

## [0.22.0] — prior session ("Phase 2.2")
Initial numbered state this changelog starts tracking from. See
`README.md`, `ADVERSARIAL_TESTING_REPORT.md`, and `PACKAGING.md` for
the full history up to this point (property-based fuzzing, the
signed-integer-overflow bug fix, PyPI naming resolution, etc.).
