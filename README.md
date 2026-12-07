<div align="center">

# HL-HexCore

**A Paged, Prefix-Sharing, Quantized KV-Cache & CUDA Attention Engine for LLM Inference**

*Engineered in C++20 and CUDA by [Happy Lite](https://github.com/HappyLite-AI)*

[![Version](https://img.shields.io/badge/Version-0.22.0-0969da)](VERSIONING.md)
[![Language](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus)](https://en.cppreference.com/w/cpp/20)
[![CUDA](https://img.shields.io/badge/CUDA-sm__75%2B-76B900?logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![Verification](https://img.shields.io/badge/Verification-24%2F24%20Passed-2ea44f)](#6-formal-verification--fuzzing-suite)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

[**Overview**](#1-overview) · [**Architecture**](#2-system-architecture) · [**Benchmarks**](#3-empirical-benchmarks) · [**Quickstart**](#4-quickstart--installation) · [**C++ & Python API**](#5-usage-examples) · [**Verification**](#6-formal-verification--fuzzing-suite) · [**Honest Status**](#7-honest-engineering-status--roadmap)

</div>

---

## 1. Overview

During autoregressive Large Language Model (LLM) decoding, every generated token must attend to the key (`K`) and value (`V`) states of all preceding tokens. As sequence lengths and concurrent batch sizes scale, the **KV cache** rapidly becomes the primary bottleneck in both GPU High-Bandwidth Memory (HBM/VRAM) capacity and memory-bus bandwidth.

**HL-HexCore** (`v0.22.0`) is a zero-dependency C++20 host block allocator and custom CUDA paged-attention engine designed for compact and frontier language models. It combines fixed-size **paged physical memory**, **copy-on-write (CoW) prefix sharing**, **revivable LRU eviction**, and **in-kernel `FP16` / `INT4` / `INT2` group-quantized attention**—reading compressed KV blocks directly inside CUDA registers without materializing full dequantized tensors in global memory.

### Memory Footprint Reduction (Llama-3-8B Configuration)
Measured using HL-HexCore's exact physical layout (`32 layers`, `8 KV heads`, `head_dim = 128`, `group_size = 32`, `block_size = 16`):

| KV Precision | Bytes / Token (All Layers) | Bytes / Block (`16` Tokens) | Single `8,192`-Token Sequence | Memory Footprint vs. FP16 |
| :--- | :---: | :---: | :---: | :---: |
| **FP16 (Baseline)** | `128 KiB` | `2.00 MiB` | `1.000 GiB` | `1.00x` (Baseline) |
| **INT4 (`group=32`)** | `48 KiB` | `0.75 MiB` (`786,432 B`) | **`0.375 GiB`** | **`0.375x` (2.67x smaller)** |
| **INT2 (`group=32`)** | `32 KiB` | `0.50 MiB` (`524,288 B`) | **`0.250 GiB`** | **`0.250x` (4.00x smaller)** |

---

## 2. System Architecture

```mermaid
flowchart LR
    S[Inference Scheduler / Runtime] -->|begin / grow / share / end| A[PagedKVCache<br/>C++20 Host Allocator]
    A -->|export_block_table| T[Contiguous Device Block Tables]
    T --> K[Paged-Attention CUDA Kernels<br/>Direct FP16 / INT4 / INT2 Read]
    P[Physical GPU KV Arena<br/>Fixed-Size Paged Blocks] --> K
    K --> O[Attention Output Tensor]
    A -.telemetry.-> M[Lock-Free Metrics &<br/>Prometheus Exporter]
```

### Core Capabilities
* **Deterministic Paged Block Allocator:** Fixed-size physical blocks, per-sequence virtual-to-physical block tables, reference counting, sequence truncation, and configurable admission watermarks.
* **Copy-on-Write (CoW) Prefix Sharing:** Multiple sequences share common system prompts or few-shot prefixes at zero memory overhead; physical block duplication occurs lazily only on the first divergent write.
* **Revivable LRU Eviction Pool:** Freed blocks remain cached in an opt-in Least-Recently-Used (LRU) pool and can be revived in nanoseconds until physical memory pressure requires reclamation.
* **Quantized CUDA Paged-Attention Kernels:** Supports `FP16`, `INT4`, and `INT2` layouts with per-group (`G = 32`) `FP16` scales. Includes single-CTA decode, chunked prefill, and opt-in Split-K parallel reductions for low-batch long-context decoding.
* **Memory-Pressure Preflight & Observability:** Includes `MemoryAvailabilityCheck` preflight guards to avoid entering the OS OOM-killer danger zone, lock-free ring buffers, scoped latency timers, an optional loopback Prometheus metrics exporter, speculative prefetch reservations, and dual error-handling APIs (`HexcoreException` or `Result<T>` status codes).
* **Zero Host Third-Party Dependencies:** `include/hexcore/host/` is strictly header-only **C++20** relying solely on the C++ Standard Library and POSIX primitives.

---

## 3. Empirical Benchmarks

All benchmarks are reproducible via `benchmarks/host/bench_paged_kv_cache.cpp` and `benchmarks/cuda/bench_paged_attention.cu` (raw execution logs are archived under `tests/cuda/results/colab_t4_2026-12-05/`).

### 3.1 Host Paged Allocator Throughput (`bench_paged_kv_cache`)
Configured for `INT4`, `head_dim = 128`, `group_size = 32`, `32 layers`, `8 KV heads`, `block_size = 16`:

| Operation | Workload Scale | Total Execution Time | Per-Call Latency | Throughput |
| :--- | :--- | :---: | :---: | :---: |
| **`grow_sequence()`** | `128,000` calls (`256 seqs × 500 steps`) | `5.45 ms` | **`42.6 ns / call`** | **`23,478,700 calls/sec`** |
| **`share_block()` (CoW Prefix)** | `5,000` shares onto `1` hot block (`refcount = 5001`) | `0.96 ms` | **`192.0 ns / call`** | **`5,208,333 calls/sec`** |
| **`export_block_table()`** | `2,000` exports (`256 seqs`, up to `2048 tokens`) | `57.61 ms` | **`28.81 µs / call`** | **`34,716 exports/sec`** |

### 3.2 CUDA Paged-Attention Kernel Latency (`bench_paged_attention` on NVIDIA Tesla T4 `sm_75`)
Single-layer paged decode execution across `32` query heads and `8` KV heads (`GQA 4:1`, `head_dim = 128`):

| Workload Configuration | KV Precision | Kernel Launch Latency | Physical KV Read Bandwidth | KV Arena Footprint (32 Layers) |
| :--- | :---: | :---: | :---: | :---: |
| **`batch = 32, seqlen = 512`** | `FP16` | `1.9533 ms` | `34.4 GB/s` | `2.00 GiB` |
| **`batch = 32, seqlen = 512`** | **`INT4`** | **`1.3717 ms` (1.42x faster)** | `18.3 GB/s` | **`0.75 GiB` (2.67x smaller)** |
| **`batch = 32, seqlen = 2048`** | `FP16` | `5.2500 – 5.6583 ms` | `47.4 – 51.1 GB/s` | `8.00 GiB` |
| **`batch = 32, seqlen = 2048`** | **`INT4`** | **`5.0600 – 5.3801 ms`** | `18.7 GB/s` | **`3.00 GiB` (2.67x smaller)** |

---

## 4. Quickstart & Installation

### 4.1 Install as a Python Package (`pip`)
Directly from GitHub (note: on PyPI the distribution name is `hexcore-llm` because `hexcore` is already taken, while the Python import namespace remains `import hexcore` — see [`PACKAGING.md`](PACKAGING.md) and [`hexcore/cuda/BUILD_AND_TEST.md`](hexcore/cuda/BUILD_AND_TEST.md) for wheel builds and CUDA extension details):
```bash
pip install git+https://github.com/HappyLite-AI/HL-HexCore.git
```

### 4.2 Build from Source (C++20 Host-Only — No GPU Required)
```bash
git clone https://github.com/HappyLite-AI/HL-HexCore.git
cd HL-HexCore

cmake -S . -B build -DHEXCORE_BUILD_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### 4.3 Full CUDA GPU Build & One-Command Verification
Specify your target NVIDIA architecture (`75` = Tesla T4, `80` = A100, `89` = L4 / RTX 4090, `90` = H100):
```bash
cmake -S . -B build -DHEXCORE_BUILD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Run the complete 24-stage verification and benchmark harness
python3 tools/full_check.py
```

---

## 5. Usage Examples

### 5.1 C++20 Host Paged KV-Cache & Copy-on-Write
*(Compiled under `-Wall -Wextra -Werror -pedantic` as part of release verification)*
```cpp
#include <hexcore/host/paged_kv_cache.hpp>
using namespace hexcore::host;

int main() {
    KVCacheConfig cfg;
    cfg.precision = KVPrecision::INT4;   // FP16, INT4, or INT2
    cfg.head_dim = 128;
    cfg.group_size = 32;                 // Quantization group size
    cfg.num_layers = 32;
    cfg.num_kv_heads = 8;
    cfg.block_size = 16;                 // Tokens per physical block
    cfg.enable_lru_eviction = true;      // Keep freed blocks revivable

    PagedKVCache cache(cfg, /*num_phys_blocks=*/1024);

    // Sequence 1 allocates a 100-token prompt
    cache.begin_sequence(1);
    cache.grow_sequence(1, 100);

    // Sequence 2 shares Sequence 1's prefix block via zero-copy reference counting
    cache.begin_sequence(2);
    const auto shared_blk = cache.blocks_for(1).front();
    cache.share_block(2, shared_blk);

    // Divergent write triggers deterministic Copy-on-Write (CoW)
    const auto private_blk = cache.copy_on_write_block(2, shared_blk);

    // Export contiguous block tables for CUDA kernel consumption
    const auto device_table = cache.export_block_table({1, 2});

    cache.end_sequence(1);
    cache.end_sequence(2);
    return 0;
}
```

---

## 6. Formal Verification & Fuzzing Suite

Release **`v0.22.0`** is gated by a **24-stage automated verification pipeline** (`24 of 24 stages passed, 0 failed, 0 skipped` on Tesla T4 `sm_75`). Raw logs are committed under [`tests/cuda/results/colab_t4_2026-12-05/`](tests/cuda/results/colab_t4_2026-12-05/):

| Verification Domain | Tooling & Coverage Executed | Status |
| :--- | :--- | :---: |
| **Host Memory & Concurrency Safety** | `AddressSanitizer (ASan)`, `UndefinedBehaviorSanitizer (UBSan)`, `ThreadSanitizer (TSan)`, `Valgrind` (`0 leaks`), `clang -Wall -Wextra -Werror -pedantic` | ✅ **21/21 CTest Passed** |
| **Host Adversarial Fuzzing** | `libFuzzer` (**`2.3M+` randomized state-machine executions** across standard and deep fuzz runs) + extreme boundary & overflow regression tests | ✅ **0 Crashes / 0 Leaks** |
| **CUDA Numerical Exactness** | Paged GPU outputs cross-checked against an independent CPU reference across `FP16`, `INT4`, and `INT2` (decode, chunked prefill, Split-K) | ✅ **100% Bit/Tolerance Match** |
| **GPU Differential Fuzzing** | `400` randomized differential fuzz configurations + 10-minute GPU soak test (`1,579` additional cases) | ✅ **1,979/1,979 Passed** |
| **GPU Hardware Sanitizers** | NVIDIA `compute-sanitizer --tool memcheck` and `--tool racecheck` across all kernel paths | ✅ **0 Memory/Race Errors** |
| **Supply-Chain & Static Analysis** | CycloneDX SBOM (`sbom/hexcore-sbom.cyclonedx.json`), `CHECKSUMS.sha256`, [`STATIC_ANALYSIS_REPORT.md`](STATIC_ANALYSIS_REPORT.md), [`COVERAGE_REPORT.md`](COVERAGE_REPORT.md) | ✅ **Verified** |

---

## 7. Honest Engineering Status & Roadmap

**HL-HexCore** (`v0.22.0`) is a rigorously verified research prototype, not yet drop-in production serving software. What you should know before deploying it:

1. **Correct, But Not Yet Bandwidth-Saturated:** On a Tesla T4 (`sm_75`), decode reaches roughly `25–53 GB/s` of the card's `~320 GB/s` theoretical memory bandwidth (`~8–17%`). A well-tuned production kernel should reach `70%+`.
2. **Quantized Latency vs. Memory Savings:** `INT4` and `INT2` reduce memory by **2.67x** and **4.00x**, and `INT4` is **1.42x faster** at `seqlen = 512` (`1.37 ms` vs. `1.95 ms`), but at `seqlen = 2048` single-layer decode latency is still close to `FP16` (`5.06 ms` vs. `5.25 ms`) until vectorized GQA register unpacking is enabled across all paths.
3. **Hardware & Quality Validation Scope:** Verified end-to-end on one GPU model (NVIDIA Tesla T4 `sm_75`). Other architectures (`sm_80`, `sm_89`, `sm_90`) compile cleanly, but end-to-end perplexity and downstream task accuracy impacts of `INT4`/`INT2` KV quantization on full models are not measured in this repository yet.
4. **Fixed Head Dimension & Sketch Headers:** Active CUDA kernels specialize on `head_dim = 128`. In addition, `include/hexcore/cuda/persistent_kernel.cuh` is an architectural header sketch and is not wired into the active runtime dispatch path.
5. **OOM-Killer Danger Zone & Thread Safety:** Allocating near total host/GPU memory limits risks triggering the OS OOM-killer before exceptions can propagate—use `MemoryAvailabilityCheck` preflight guards (see [`ADVERSARIAL_TESTING_REPORT.md`](ADVERSARIAL_TESTING_REPORT.md)). `PagedKVCache` is intentionally not thread-safe on the hot path (`42.6 ns/call`); synchronize externally (see [`SECURITY.md`](SECURITY.md)).

### Roadmap
* Optimize the decode kernel toward `>=70%` of peak memory bandwidth and make `INT4` consistently faster than `FP16` across all sequence lengths.
* Measure perplexity and task accuracy of `FP16` vs. `INT4` vs. `INT2` KV cache on `HL-Code-400M` and Llama-family models.
* Verify on Ampere (`A100`), Ada (`L4` / `RTX 4090`), and Hopper (`H100`) GPUs and benchmark head-to-head against `vLLM` and `FlashInfer`.
* Support `head_dim = 64` / `256`, `FP8` KV layouts, and publish prebuilt `hexcore-llm` wheels to PyPI.

---

## 8. Repository Structure

```text
include/hexcore/host/   Header-only C++20 allocator, CoW, LRU, metrics, Prometheus exporter, fault tolerance
include/hexcore/cuda/   CUDA paged-attention and quantized layout headers (FP16 / INT4 / INT2)
src/cuda/               CUDA kernel implementations (decode, chunked prefill, Split-K, quantizer)
hexcore/                Python package bindings (pybind11 host API & PyTorch CUDA extension)
benchmarks/             Host allocator micro-benchmarks and CUDA paged-attention benchmarks
tests/                  Host C++, CUDA, and Python test suites + archived Tesla T4 verification logs
fuzz/                   libFuzzer targets for allocator state-machine fuzzing (2.3M+ executions)
tools/                  full_check.py (24-stage verification runner) and CPU mock CUDA runtime
docs/                   Generated Doxygen API documentation
sbom/                   CycloneDX SBOM metadata
```

---

## 9. Citation & Attribution

**HL-HexCore** is engineered by **Rasuljanov Muhammadali** (Founder & CEO of **Happy Lite**), building compact, compute-efficient language models (`HL-Code-Tokenizer-32K`, `HL-Code-400M`) and low-level C++/CUDA inference infrastructure.

```bibtex
@software{rasuljanov2026hlhexcore,
  author       = {Rasuljanov, Muhammadali},
  title        = {{HL-HexCore: A Paged, Prefix-Sharing, Quantized KV-Cache and CUDA Attention Engine}},
  version      = {0.22.0},
  year         = {2026},
  organization = {Happy Lite},
  url          = {https://github.com/HappyLite-AI/HL-HexCore},
  license      = {Apache-2.0}
}
```

* **GitHub Organization:** [HappyLite-AI](https://github.com/HappyLite-AI)
* **Hugging Face:** [HappyLite1](https://huggingface.co/HappyLite1)
* **Kaggle Models:** [happylite](https://www.kaggle.com/happylite)
* **X (Twitter):** [@Happy__Lite](https://x.com/Happy__Lite)
* **LinkedIn:** [Rasuljanov Muhammadali](https://www.linkedin.com/in/rasuljanov-muhammadali-34b241404)
* **Security & Contact:** [ttshavqatsiz@gmail.com](mailto:ttshavqatsiz@gmail.com)
