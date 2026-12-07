<div align="center">

# HL-HexCore

**A Paged, Prefix-Sharing, Quantized KV-Cache & CUDA Attention Engine for LLM Inference**

*Engineered in C++20 and CUDA by [Happy Lite](https://github.com/HappyLite-AI)*

[![Language](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus)](https://en.cppreference.com/w/cpp/20)
[![CUDA](https://img.shields.io/badge/CUDA-sm__75%2B-76B900?logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![Verification](https://img.shields.io/badge/Verification-24%2F24%20Passed-success)](#6-formal-verification--fuzzing-suite)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

[**Overview**](#1-overview) · [**Architecture**](#2-system-architecture) · [**Benchmarks**](#3-empirical-benchmarks) · [**Quickstart**](#4-quickstart--installation) · [**C++ & Python API**](#5-usage-examples) · [**Verification**](#6-formal-verification--fuzzing-suite) · [**Engineering Status**](#7-honest-engineering-status--roadmap)

</div>

---

## 1. Overview

During autoregressive Large Language Model (LLM) decoding, every generated token must attend to the key (`K`) and value (`V`) states of all preceding tokens. As sequence lengths and concurrent batch sizes scale, the **KV cache** rapidly becomes the primary bottleneck in both GPU High-Bandwidth Memory (HBM/VRAM) capacity and memory-bus bandwidth.

**HL-HexCore** is a zero-dependency C++20 host block allocator and custom CUDA paged-attention engine designed for compact and frontier language models. It combines fixed-size **paged physical memory**, **copy-on-write (CoW) prefix sharing**, **revivable LRU eviction**, and **in-kernel `FP16` / `INT4` / `INT2` group-quantized attention**—reading compressed KV blocks directly inside CUDA registers without materializing full dequantized tensors in global memory.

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
* **Production Observability & Fault Tolerance:** Built-in lock-free ring buffers, scoped latency timers, an optional loopback Prometheus metrics exporter, speculative prefetch reservations, and dual error-handling APIs (`HexcoreException` or `Result<T>` status codes).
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

# Run the complete verification and benchmark harness
python3 tools/full_check.py
```

---

## 5. Usage Examples

### 5.1 C++20 Host Paged KV-Cache & Copy-on-Write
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

Every release of **HL-HexCore** is gated by a **24-stage automated verification pipeline** (`24 passed, 0 failed, 0 skipped` on Tesla T4 `sm_75`):

| Verification Domain | Tooling & Coverage Executed | Status |
| :--- | :--- | :---: |
| **Host Memory & Concurrency Safety** | `AddressSanitizer (ASan)`, `UndefinedBehaviorSanitizer (UBSan)`, `ThreadSanitizer (TSan)`, `Valgrind` (`0 leaks`), `clang -Wall -Wextra -Werror -pedantic` | ✅ **21/21 CTest Passed** |
| **Host Adversarial Fuzzing** | `libFuzzer` (~1,000,000 randomized state-machine executions) + extreme boundary & overflow regression tests | ✅ **0 Crashes / 0 Leaks** |
| **CUDA Numerical Exactness** | Paged GPU outputs cross-checked against an independent CPU reference across `FP16`, `INT4`, and `INT2` (decode, chunked prefill, Split-K) | ✅ **100% Bit/Tolerance Match** |
| **GPU Differential Fuzzing** | `400` randomized differential fuzz configurations + 10-minute GPU soak test (`1,579` additional cases) | ✅ **1,979/1,979 Passed** |
| **GPU Hardware Sanitizers** | NVIDIA `compute-sanitizer --tool memcheck` and `--tool racecheck` across all kernel paths | ✅ **0 Memory/Race Errors** |
| **Supply-Chain Integrity** | CycloneDX Software Bill of Materials (`sbom/hexcore-sbom.cyclonedx.json`) & `CHECKSUMS.sha256` | ✅ **Verified** |

---

## 7. Honest Engineering Status & Roadmap

**HL-HexCore** (`v0.1.0`) is an actively developed systems engineering project. We maintain strict transparency regarding current capabilities and hardware limits:

1. **Correctness First, Kernel Bandwidth Next:** On Tesla T4 (`sm_75`), the current paged CUDA kernel achieves `~34–53 GB/s` (`~11–17%` of theoretical `320 GB/s` peak bandwidth). While `INT4` already outperforms `FP16` by **1.42x** at `seqlen = 512` (`1.37 ms` vs. `1.95 ms`), ongoing `v0.2+` work focuses on GQA head fusion, `128-bit` vectorized loads, and warp-shuffle reductions to target `>50–70%` peak bandwidth.
2. **Hardware Validation Scope:** Verified end-to-end on NVIDIA Tesla T4 (`sm_75`). Ampere (`sm_80`), Ada (`sm_89`), and Hopper (`sm_90`) targets compile cleanly without register spilling and are scheduled for hardware CI benchmarking.
3. **Head Dimension Support:** Current CUDA kernels specialize on `head_dim = 128` (matching Llama-3 and Happy Lite's `HL-Code` architecture family). Template specialization for `head_dim = 64` and `256` is planned.
4. **Synchronization Contract:** `PagedKVCache` is intentionally single-threaded on the host hot path (`42.6 ns/call`) to avoid mutex contention; multi-threaded callers synchronize externally or via `LockFreeRingBuffer` (see [`SECURITY.md`](SECURITY.md)).

---

## 8. Repository Structure

```text
include/hexcore/host/   Header-only C++20 allocator, CoW, LRU, metrics, Prometheus exporter, fault tolerance
include/hexcore/cuda/   CUDA paged-attention and quantized layout headers (FP16 / INT4 / INT2)
src/cuda/               CUDA kernel implementations (decode, chunked prefill, Split-K, quantizer)
hexcore/                Python package bindings (pybind11 host API & PyTorch CUDA extension)
benchmarks/             Host allocator micro-benchmarks and CUDA paged-attention benchmarks
tests/                  Host C++, CUDA, and Python test suites + archived Tesla T4 verification logs
fuzz/                   libFuzzer targets for allocator state-machine fuzzing
tools/                  full_check.py (24-stage verification runner) and CPU mock CUDA runtime
sbom/                   CycloneDX SBOM metadata
```

---

## 9. Citation & Attribution

**HL-HexCore** is engineered by **Rasuljanov Muhammadali** (Founder & CEO of **Happy Lite**), building compact, compute-efficient language models (`HL-Code-Tokenizer-32K`, `HL-Code-400M`) and low-level C++/CUDA inference infrastructure.

```bibtex
@software{rasuljanov2026hlhexcore,
  author       = {Rasuljanov, Muhammadali},
  title        = {{HL-HexCore: A Paged, Prefix-Sharing, Quantized KV-Cache and CUDA Attention Engine}},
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
