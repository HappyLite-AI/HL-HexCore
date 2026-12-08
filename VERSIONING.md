# Versioning policy

HexCore follows [Semantic Versioning 2.0.0](https://semver.org/):
`MAJOR.MINOR.PATCH`. Current version: `1.0.0` (see `setup.py`'s
`version=` field — the single source of truth; nothing else should
declare a version number that can drift out of sync with it).

The rules below describe the *intent* the project follows: breaking
changes are flagged consistently rather than silently shipped as patch
bumps, and consumers evaluating it for production use know exactly
what a version bump promises.

## What counts as breaking (MAJOR, or a flagged 0.x jump)

- Any signature change to a public C++ API in `include/hexcore/host/`
  or `include/hexcore/cuda/` (removing/renaming a method, changing
  parameter types, changing thrown exception types).
- Any change to the `DeviceBlockTable` memory layout the GPU kernels
  consume — this is the actual contract between host and device code;
  see `test_layout_consistency.cpp`'s doc comment for why this one is
  treated as sacred.
- Any change to the Python binding surface (`hexcore.host.*`,
  `hexcore.cuda.*`) that isn't purely additive.
- Any change to the Prometheus metric names/types exposed by
  `PrometheusExporter::render()` — a dashboard or alert rule built
  against `hexcore_cache_hit_ratio` as a `gauge` breaks silently if
  that becomes a `counter` or gets renamed. Metric names are a public
  API surface, not an implementation detail.
- Raising the minimum supported C++ standard, Python version, or CUDA
  toolkit version.

## What counts as MINOR

- New public methods, new classes, new optional constructor
  parameters with defaults.
- New CI jobs, new documentation, new metrics *added* to the exporter
  (as opposed to changed/removed).
- Performance improvements that don't change observable behavior.

## What counts as PATCH

- Bug fixes that don't change any documented behavior (e.g. the
  signed-integer-overflow fix described in
  `ADVERSARIAL_TESTING_REPORT.md` would have been a PATCH release).
- Documentation-only changes.
- Adding tests, static analysis, or CI coverage without touching
  shipped code paths.

## The CUDA carve-out (read this before assuming version numbers mean what they usually mean)

Everything above describes the *policy*. The *practice*, honestly:

- Version numbers up to and including `0.22.0` were only ever
  validated against the host/CPU + Python surface — a `0.22.0` tag is
  a claim about the host code only.
- The `1.0.0` release (2026-12-08) is the first version whose CUDA
  kernels were built and tested on real GPU hardware: a 24-stage
  verification pipeline passed on an NVIDIA Tesla T4 (`sm_75`), with
  raw logs under `tests/cuda/results/colab_t4_2026-12-05/`.
- Other architectures (`sm_80`, `sm_89`, `sm_90`) compile cleanly but
  remain hardware-unverified. Until they are tested end-to-end,
  version numbers cover the host library plus T4-verified CUDA; other
  GPUs are best-effort. This will be called out in this file's
  changelog entry the first time CUDA gets hardware-verified CI on
  more than one architecture (see `.github/workflows/ci.yml`'s
  `cuda-tests` job, currently `if: false`).

## Pre-1.0 stability note (history)

Per semver's own rules, `0.x.y` carried no compatibility guarantee at
all — a `0.22.0` → `0.23.0` bump was technically allowed to break
anything. The project didn't use that license casually: the
MINOR/PATCH distinctions above were followed in the `0.x` line too,
specifically so that early adopters got a meaningful signal. The
`1.0.0` release (2026-12-08) marks the first hardware-verified
release (Tesla T4, `sm_75`); from `1.0.0` onward the compatibility
guarantee described above applies to every future release.
