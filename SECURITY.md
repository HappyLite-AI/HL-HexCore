# Security

This file indexes every security-relevant piece of work in this repo.
It intentionally does not duplicate the full detail already written
elsewhere — each section below is a short summary with a pointer to
the source of truth.

## Reporting a vulnerability

This is a research/prototype project (see `README.md`'s status
banner), not a maintained product with a formal disclosure process
yet. If you find a real security issue, open a GitHub issue describing
it, or contact the author (see `README.md`) directly for anything
sensitive enough that public disclosure before a fix feels wrong.

## 1. C++ memory safety and robustness (the core library)

This is the most important section for a memory allocator, and it's
covered in dedicated files rather than here — but summarized:

- **Sanitizers**: every host test file is verified clean under
  AddressSanitizer + UndefinedBehaviorSanitizer (GCC and Clang both),
  and the concurrency primitives (`LockFreeRingBuffer`,
  `SpeculativeAllocator`) are additionally verified under
  ThreadSanitizer, including a 16-real-thread stress test.
- **`PagedKVCache` is NOT thread-safe** -- this was previously
  undocumented and is now stated explicitly on the class itself
  (`paged_kv_cache.hpp`) and empirically proven via
  `tests/host/test_concurrent_misuse.cpp` (reliably triggers a real
  ThreadSanitizer-detected data race when two threads call it
  concurrently without external synchronization). **This matters for
  security posture, not just correctness**: an application embedding
  HexCore that shares one `PagedKVCache` instance across worker
  threads without its own mutex around every call is exposed to
  memory corruption from an internal data race, not merely incorrect
  results. Callers needing concurrent access must add their own
  synchronization (e.g. a mutex wrapping every call into a shared
  instance) -- this is a caller responsibility this library does not
  and will not enforce internally (a global lock would defeat the
  point of a low-latency allocator on the hot path).
- **Fuzzing**: 2.3M+ cumulative libFuzzer executions against the
  allocator's public API, zero crashes.
- **Valgrind**: 0 leaks, 0 errors.
- **Adversarial/stress testing** (multiple rounds — extreme boundary
  values, double-free/use-after-free attempts, malformed config
  values, memory-pressure testing): full detail, including bugs found
  and fixed, in **`ADVERSARIAL_TESTING_REPORT.md`**.
- **Static analysis** (cppcheck, clang-tidy): findings, fixes, and
  documented-not-fixed decisions with rationale in
  **`STATIC_ANALYSIS_REPORT.md`**.
- **ABI stability**: `tests/host/test_abi_stability.cpp` pins enum
  values and struct layouts with `static_assert`, verified to actually
  catch a deliberately-introduced breaking change (not just pass
  trivially by construction).

### Known resource-exhaustion finding: the OOM-killer danger zone

The most significant finding from adversarial testing is a
denial-of-service-class issue, not a memory-corruption one: a
`PagedKVCache` constructed with a `num_phys_blocks` value that's
large-but-not-absurd relative to actually available system memory can
cause the **entire host process** to be SIGKILLed by the Linux kernel's
OOM killer during construction — bypassing C++ exception handling
entirely. This matters for security posture specifically because it
means **untrusted or miscalculated input feeding into
`num_phys_blocks`** (e.g. from a scheduler bug, or in principle a
malicious request if that value is ever derived from external input)
could take down a serving process with no catchable error, which is a
DoS vector distinct from — and not caught by — memory-safety
sanitizers.

**Mitigation**: `hexcore::host::verify_safe_to_allocate(num_phys_blocks)`
is available as an opt-in pre-flight check that converts this into a
clean, catchable `HexcoreOOMException` before the danger zone is ever
reached. It is **not** called automatically (see `VERSIONING.md` on
breaking-change policy) — callers who accept `num_phys_blocks` from
any untrusted or derived source should call this themselves. Full
detail, the empirically-measured danger-zone boundaries, and further
mitigation options not yet implemented: `ADVERSARIAL_TESTING_REPORT.md`'s
"Session 3" section.

### `share_block()` unbounded growth

A separate, lower-severity finding: repeatedly calling
`share_block(seq_id, block_id)` for the same pair has no cap and will
eventually exhaust memory (via a clean `std::bad_alloc`, not a crash)
under a caller bug that redundantly loops on this call. Documented
directly on the method in `paged_kv_cache.hpp`; not changed (project
owner's explicit decision — see `ADVERSARIAL_TESTING_REPORT.md`).

## 2. Python dependency vulnerability scanning

Ran against the package's declared dependencies (`setuptools>=68`,
`wheel`, `pybind11>=2.11`, and the optional CUDA extra `torch>=2.0`),
using [pip-audit](https://github.com/pypa/pip-audit) (queries the
Python Packaging Advisory Database, the same source used by GitHub's
Dependabot):

```
$ pip-audit -r hexcore_deps.txt
No known vulnerabilities found
```

**Scope and honesty about what this does and doesn't cover:**
- This covers the *declared* Python dependencies only. It does not
  cover the CUDA toolkit / driver itself, the C++ standard library, or
  any system packages — those need their own scanning (e.g. `apt`
  security updates, NVIDIA's own CUDA toolkit security bulletins).
- "No known vulnerabilities" reflects the advisory database's state on
  the day this was run — it is not a permanent guarantee. Re-run
  `pip-audit` periodically (and before each release); Dependabot
  below covers the continuous part.
- `torch` is a large dependency with its own transitive dependency
  tree (CUDA runtime bindings, NVIDIA math libraries, etc. — see the
  SBOM below). Those transitive dependencies were included in the
  scan since `pip-audit` resolves the full tree, not just top-level
  packages.

**Automatic, ongoing coverage (not just a one-time scan):**
- `.github/dependabot.yml` — weekly automatic PRs for outdated/vulnerable
  `pip` and `github-actions` dependencies.
- `pip-audit` and the SBOM regeneration are **manual** steps (they are
  no longer run by CI, which now only builds and tests the C++ code).
  Run them before each release and diff the SBOM against the committed
  copy.

### SBOM (Software Bill of Materials)

`sbom/hexcore-sbom.cyclonedx.json` — CycloneDX-format SBOM generated
by the same `pip-audit` run (`pip-audit -f cyclonedx-json`), listing
every resolved package (29 components at time of generation, including
torch's full transitive tree: CUDA bindings, cuBLAS, cuDNN-adjacent
NVIDIA libraries, filelock, fsspec, networkx, sympy, etc.) with exact
resolved versions.

**Not covered by this SBOM:** the C++ source itself has no third-party
runtime dependencies (by design — see `metrics.hpp` and
`prometheus_exporter.hpp` header comments on staying dependency-free),
so there is nothing to list there beyond the standard library and
POSIX sockets.

## 3. Secrets handling

HexCore itself needs no credentials, API keys, or network access to
build, test, or run: the host library depends only on the C++ standard
library and POSIX, and CI (`.github/workflows/ci.yml`) uses no
repository secrets and has read-only (`contents: read`) permissions.

- **`.gitignore`** still excludes `.env` / `.env.*` as a safety net.
- **If you ever paste a real API key into a chat, commit, or file**:
  treat it as compromised and rotate it immediately, regardless of
  whether it was actually committed. Git history is effectively
  permanent even after a later "fix," and public-repo secret scanners
  (including GitHub's own push protection) actively look for exactly
  this pattern.
- **If you previously ran the removed automation** (it used
  `GROQ_API_KEY`, `X_*` and `LINKEDIN_*` secrets): delete those
  repository secrets in GitHub → Settings → Secrets and variables →
  Actions, and revoke the tokens at the provider.

## 3a. Prometheus exporter exposure

`PrometheusExporter` binds to `127.0.0.1` by default and has **no
authentication**. Pass `"0.0.0.0"` (4th constructor argument) only
behind a firewall or reverse proxy. Each client gets a 2 s send/receive
timeout so one idle connection cannot block scrapes.

## 4. Recommended follow-up before production use

- [ ] Formal, published vulnerability-disclosure process if/when this
      moves beyond research/prototype status.
- [ ] Pin exact dependency versions (not just lower bounds like
      `pybind11>=2.11`) for reproducible builds, with a deliberate
      process for bumping them.
- [ ] Regenerate and diff the SBOM on every release, not just in CI.
- [ ] A GPU-side security/robustness pass equivalent to the CPU-side
      adversarial testing, once real GPU hardware is available (see
      `README.md`'s "What's NOT verified" table) — CUDA kernels can
      have their own memory-safety classes of bug (out-of-bounds
      shared-memory access, race conditions across warps) that host-side
      sanitizers cannot detect at all.
