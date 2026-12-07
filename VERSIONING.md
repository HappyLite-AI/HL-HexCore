# Versioning policy

HexCore follows [Semantic Versioning 2.0.0](https://semver.org/):
`MAJOR.MINOR.PATCH`. Current version: `0.22.0` (see `setup.py`'s
`version=` field — the single source of truth; nothing else should
declare a version number that can drift out of sync with it).

Because the `0.x` line means "no API stability guarantee yet" under
semver itself, the rules below describe the *intent* the project is
building toward, so that consumers evaluating it for production use
know what to expect once it reaches `1.0.0` — and so that even in the
`0.x` line, breaking changes are flagged consistently rather than
silently shipped as patch bumps.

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
this project's CUDA kernels have never been compiled or run on real
GPU hardware (see `README.md`, `ADVERSARIAL_TESTING_REPORT.md`). That
means:

- Version numbers to date have only ever been validated against the
  host/CPU + Python surface. A `0.22.0` tag is **not** a claim that
  the CUDA kernels at that tag are correct, stable, or even
  compilable — it's a claim about the host code only.
- Until the CUDA path has been built + tested on real hardware at
  least once, treat any version number as versioning *the host
  library*, with CUDA support along for the ride at "best effort,
  unverified" status. This will be called out explicitly in this
  file's changelog entry the first time CUDA gets real
  hardware-verified CI (see `.github/workflows/ci.yml`'s `cuda-tests`
  job, currently `if: false`) — that's the point at which version
  numbers start meaning what semver users expect them to mean for the
  *whole* package, not just the host half.

## Pre-1.0 stability note

Per semver's own rules, `0.x.y` carries no compatibility guarantee at
all — a `0.22.0` → `0.23.0` bump is technically allowed to break
anything. This project doesn't intend to use that license casually:
the MINOR/PATCH distinctions above are followed in the `0.x` line too,
specifically so that early adopters get a meaningful signal. `1.0.0`
will be cut once (a) the CUDA kernels are hardware-verified, and (b)
the API surface has held stable through at least one full deprecation
cycle for anything changed along the way.
