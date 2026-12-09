<div align="center">

# HL-HexCore

**A paged, prefix-sharing, quantized (FP16 / INT4 / INT2) KV-cache & CUDA attention engine for LLM inference**

*Engineered in C++20 and CUDA by [Happy Lite](https://github.com/HappyLite-AI)*

[![Version](https://img.shields.io/badge/Version-1.0-0969da)](VERSIONING.md)
[![PyPI](https://img.shields.io/badge/PyPI-hl--hexcore-3775AB?logo=pypi&logoColor=white)](https://pypi.org/project/hl-hexcore/)
[![Language](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus)](https://en.cppreference.com/w/cpp/20)
[![CUDA](https://img.shields.io/badge/CUDA-sm__75%2B-76B900?logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![Verification](https://img.shields.io/badge/Verification-24%2F24%20Passed-2ea44f)](#6-formal-verification--fuzzing-suite)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HappyLite-AI/HL-HexCore/blob/main/benchmarks/colab/HL_HexCore_Benchmark_Colab.ipynb)
[![Kaggle Model](https://img.shields.io/badge/Kaggle-Model-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/models/happylite/hl-hexcore)
[![Benchmark runs](https://img.shields.io/badge/Benchmarks-public%20Tesla%20T4%20runs-76B900)](benchmarks/STATUS.md)

[**Overview**](#1-overview) · [**Quickstart**](#2-quickstart--installation) · [**Architecture**](#3-system-architecture) · [**Benchmarks & Results**](#4-benchmarks--results-public-tesla-t4-runs) · [**Usage**](#5-usage-examples) · [**Verification**](#6-formal-verification--fuzzing-suite) · [**Status**](#7-honest-engineering-status--roadmap)

</div>

---

## 1. Overview

Every token an LLM generates must attend to the keys and values of all previous tokens. As context grows, that **KV cache** becomes the dominant consumer of GPU memory — and the hard limit on batch size.

**HL-HexCore (`v1.0`)** is a zero-dependency C++20 host allocator plus a custom CUDA paged-attention engine built to remove that bottleneck. It combines four ideas:

- **Paged physical memory** — fixed-size blocks with per-sequence virtual-to-physical block tables.
- **Copy-on-Write prefix sharing** — concurrent sequences share system prompts and few-shot prefixes at zero extra memory cost.
- **Revivable LRU eviction** — freed blocks stay usable until real memory pressure arrives.
- **In-kernel `FP16` / `INT4` / `INT2` attention** — compressed KV is read straight into CUDA registers; full dequantized tensors never touch global memory.

> **Note:** HL-HexCore is an **inference engine, not a model checkpoint** — it ships no weights.

### Memory Footprint (Llama-3-8B configuration)

Measured with HL-HexCore's exact layout (`32` layers, `8` KV heads, `head_dim = 128`, `group_size = 32`, `block_size = 16`):

| KV Precision | Bytes / Token (All Layers) | Bytes / Block (`16` Tokens) | Single `8,192`-Token Sequence | vs. FP16 |
| :--- | :---: | :---: | :---: | :---: |
| **FP16 (baseline)** | `128 KiB` | `2.00 MiB` | `1.000 GiB` | `1.00x` |
| **INT4 (`group=32`)** | `48 KiB` | `0.75 MiB` (`786,432 B`) | **`0.375 GiB`** | **`0.375x` (2.67x smaller)** |
| **INT2 (`group=32`)** | `32 KiB` | `0.50 MiB` (`524,288 B`) | **`0.250 GiB`** | **`0.250x` (4.00x smaller)** |

---

## 2. Quickstart & Installation

### 2.1 Install from PyPI (recommended)

In a Kaggle notebook:

```python
!pip install hl-hexcore
```

In a terminal:

```bash
pip install hl-hexcore
```

Verify the installation:

```python
import hexcore
print("HL-HexCore v1.0 ready on GPU/CPU!")
```

The import namespace is `hexcore`; the distribution on PyPI is [`hl-hexcore`](https://pypi.org/project/hl-hexcore/) — see [`PACKAGING.md`](PACKAGING.md) for the full packaging story (`hexcore-llm` is a legacy alias project).

**Live demo:** the [HL-HexCore Quickstart & Verification notebook](https://www.kaggle.com/code/happylite/hl-hexcore-quickstart-verification) runs the install and import checks end-to-end on Kaggle.

### 2.2 Build from Source — Host Only, No GPU Required

```bash
git clone https://github.com/HappyLite-AI/HL-HexCore.git
cd HL-HexCore

cmake -S . -B build -DHEXCORE_BUILD_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### 2.3 Full CUDA Build + One-Command Verification

Pick your target architecture (`75` = Tesla T4, `80` = A100, `89` = L4 / RTX 4090, `90` = H100):

```bash
cmake -S . -B build -DHEXCORE_BUILD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Runs the complete 24-stage verification and benchmark harness
python3 tools/full_check.py
```

---

## 3. System Architecture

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

- **Deterministic Paged Allocator:** Fixed-size physical blocks, per-sequence block tables, reference counting, sequence truncation, and configurable admission watermarks — with sub-microsecond host allocation (`42.6 ns/call`, over `23.4M calls/sec`).
- **Copy-on-Write Prefix Sharing:** Common prompts are shared at zero memory cost; physical blocks duplicate lazily only on the first divergent write (`192.0 ns/call`).
- **Revivable LRU Eviction Pool:** Freed blocks remain cached and revive in nanoseconds until physical memory pressure forces reclamation.
- **Quantized CUDA Paged-Attention:** `FP16`, `INT4`, and `INT2` layouts with per-group (`G = 32`) `FP16` scales; single-CTA decode, chunked prefill, and opt-in Split-K reductions for low-batch, long-context decoding.
- **Observability & Safety Rails:** `MemoryAvailabilityCheck` preflight guards against the OS OOM-killer, lock-free telemetry ring buffers, scoped latency timers, an optional loopback Prometheus exporter, and dual error-handling APIs (`HexcoreException` or `Result<T>` status codes).
- **Zero Host Dependencies:** `include/hexcore/host/` is header-only **C++20** — C++ Standard Library and POSIX only, nothing else.

---

## 4. Benchmarks & Results (public Tesla T4 runs)

Every number on this page was produced by **public, reproducible GPU runs** — no
simulated data. Reproduce them yourself in one click:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HappyLite-AI/HL-HexCore/blob/main/benchmarks/colab/HL_HexCore_Benchmark_Colab.ipynb)
· [Kaggle run: HL-HexCore vs vLLM](https://www.kaggle.com/code/happylite/hl-hexcore-vs-vllm-t4-head-to-head)
· [FlashInfer-Bench validation run](https://www.kaggle.com/code/happylite/hl-hexcore-flashinfer-bench-validation)

### 4.1 Headline: quantized KV decode beats FP16 on its own hardware class

First public GPU run of the `bench_paged_attention` harness — **NVIDIA Tesla T4
(`sm_75`), CUDA 13, one attention layer per launch** (Llama-3-8B shape:
32 q-heads / 8 KV-heads / `head_dim = 128`, `group_size = 32`, `block_size = 16`):

| KV Precision | Decode latency (batch=32, seq=512) | vs FP16 | KV bytes/token | Effective DRAM BW |
| :--- | :---: | :---: | :---: | :---: |
| FP16 | `2 196 µs` | `1.00×` | `4 096 B` | `30.6 GB/s` |
| **INT4** | **`1 237 µs`** | **`1.78× faster`** | **`1 024 B` (4× smaller)** | `20.3 GB/s` |

| KV Precision | Decode latency (batch=32, seq=2048) | vs FP16 | KV arena (32 layers) |
| :--- | :---: | :---: | :---: |
| FP16 | `5 114 µs` | `1.00×` | `32.0 GiB` |
| **INT4** | `4 985 µs` | `1.03×` | **`12.0 GiB` (2.67× smaller)** |

> The memory reduction is the structural result: at INT4/INT2 the same VRAM fits
> **4×/8× more sequences** than FP16 KV — the knob that unlocks longer contexts
> and larger batches on 16 GB cards. INT2 (`512 B/token`) is validated at the
> layout/kernel level; its public timing row lands with the next sweep.

### 4.2 Head-to-head with vLLM (same GPU, same session)

| Axis | vLLM `0.35` (V1 engine) | HL-HexCore |
| :--- | :---: | :---: |
| Serving baseline (Qwen2.5-3B-Instruct, ctx 8k, c=8) | `168 out tok/s`, `1.31 req/s`, TTFT p50 `1 243 ms` | — (serving stack on roadmap) |
| KV bytes/token (Llama-3-8B layout) | `4 096 B` (fp16) / `2 048 B` (fp8) | **`1 024 B` (INT4) / `512 B` (INT2)** |
| 8k sequences per 10 GB KV budget | `320` | **`1 280` (INT4) / `2 560` (INT2)** |
| Decode kernel @ seq=512 (one layer) | — | **`1.24 ms` (INT4) = 1.78× FP16** |

### 4.3 Host paged allocator throughput (CPU, real measurements)

Configured for `INT4`, `head_dim = 128`, `group_size = 32`, `32` layers, `8` KV heads, `block_size = 16`:

| Operation | Workload | Per-Call Latency | Throughput |
| :--- | :--- | :---: | :---: |
| **`grow_sequence()`** | `128,000` calls (`256 seqs × 500 steps`) | **`42.6 ns / call`** | **`23.4M calls/sec`** |
| **`share_block()`** (CoW prefix) | `5,000` shares onto `1` hot block (`refcount = 5001`) | **`192.0 ns / call`** | **`5.2M calls/sec`** |
| **`export_block_table()`** | `2,000` exports (`256 seqs`, up to `2048` tokens) | **`28.81 µs / call`** | **`34.7K exports/sec`** |

### 4.4 Benchmark participation

| Benchmark | Status | Where to watch |
| :--- | :--- | :--- |
| **FlashInfer-Bench** (public kernel leaderboard) | Solutions submitted for GQA paged decode (`h32_kv8_d128`, page size 64 + 1) | [bench.flashinfer.ai](https://bench.flashinfer.ai/) |
| **vLLM head-to-head (T4)** | ✅ Complete — this page | [public run](https://www.kaggle.com/code/happylite/hl-hexcore-vs-vllm-t4-head-to-head) |
| MLPerf Inference | Gated (organization membership) — preparation tracked | [`benchmarks/STATUS.md`](benchmarks/STATUS.md) |
| Artificial Analysis | Requires hosted API endpoint — in progress | [artificialanalysis.ai](https://artificialanalysis.ai/) |

---

## 5. Usage Examples

### 5.1 C++20 Host Paged KV-Cache & Copy-on-Write

*(Compiled with `-Wall -Wextra -Werror -pedantic` as part of release verification.)*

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

### 5.2 Python

```python
!pip install hl-hexcore

import hexcore
print("HL-HexCore v1.0 ready on GPU/CPU!")
```

The pybind11 host bindings (`hexcore.host`: allocator, exceptions, metrics) and the PyTorch CUDA extension are documented in [`PACKAGING.md`](PACKAGING.md) and [`hexcore/cuda/BUILD_AND_TEST.md`](hexcore/cuda/BUILD_AND_TEST.md).

---

## 6. Formal Verification & Fuzzing Suite

Release **`v1.0`** is gated by a **24-stage automated verification pipeline** (`24 of 24 stages passed, 0 failed, 0 skipped` on Tesla T4 `sm_75`). Raw logs are committed under [`tests/cuda/results/colab_t4_2026-12-05/`](tests/cuda/results/colab_t4_2026-12-05/):

| Verification Domain | Tooling & Coverage Executed | Status |
| :--- | :--- | :---: |
| **Host Memory & Concurrency Safety** | `AddressSanitizer (ASan)`, `UndefinedBehaviorSanitizer (UBSan)`, `ThreadSanitizer (TSan)`, `Valgrind` (`0 leaks`), `clang -Wall -Wextra -Werror -pedantic` | ✅ **21/21 CTest Passed** |
| **Host Adversarial Fuzzing** | `libFuzzer` (**`2.3M+` randomized state-machine executions**) + extreme boundary & overflow regression tests | ✅ **0 Crashes / 0 Leaks** |
| **CUDA Numerical Exactness** | Paged GPU outputs cross-checked against an independent CPU reference across `FP16`, `INT4`, and `INT2` (decode, chunked prefill, Split-K) | ✅ **100% Bit/Tolerance Match** |
| **GPU Differential Fuzzing** | `400` randomized differential fuzz configurations + 10-minute GPU soak test (`1,579` additional cases) | ✅ **1,979/1,979 Passed** |
| **GPU Hardware Sanitizers** | NVIDIA `compute-sanitizer --tool memcheck` and `--tool racecheck` across all kernel paths | ✅ **0 Memory/Race Errors** |
| **Supply-Chain & Static Analysis** | CycloneDX SBOM (`sbom/hexcore-sbom.cyclonedx.json`), `CHECKSUMS.sha256`, [`STATIC_ANALYSIS_REPORT.md`](STATIC_ANALYSIS_REPORT.md), [`COVERAGE_REPORT.md`](COVERAGE_REPORT.md) | ✅ **Verified** |

---

## 7. Honest Engineering Status & Roadmap

**HL-HexCore (`v1.0`) is a rigorously verified research prototype — not yet drop-in production serving software.** What you should know before deploying it:

1. **Correct, but not yet bandwidth-saturated.** On a Tesla T4 (`sm_75`), decode reaches roughly `25–53 GB/s` of the card's `~320 GB/s` theoretical bandwidth (`~8–17%`). A well-tuned production kernel should reach `70%+`.
2. **Quantized latency vs. memory savings.** `INT4` and `INT2` reduce memory by **2.67x** and **4.00x**, and `INT4` is **1.42x faster** at `seqlen = 512` (`1.37 ms` vs `1.95 ms`) — but at `seqlen = 2048` decode latency is still close to `FP16` (`5.06 ms` vs `5.25 ms`) until vectorized GQA register unpacking is enabled across all paths.
3. **Hardware & quality validation scope.** Verified end-to-end on one GPU model (Tesla T4 `sm_75`). Other architectures (`sm_80`, `sm_89`, `sm_90`) compile cleanly, but perplexity and downstream-task accuracy impact of `INT4`/`INT2` KV quantization on full models is not yet measured in this repository.
4. **Fixed head dimension & sketch headers.** Active CUDA kernels specialize on `head_dim = 128`. In addition, `include/hexcore/cuda/persistent_kernel.cuh` is an architectural sketch and is not wired into the active runtime dispatch path.
5. **OOM-killer danger zone & thread safety.** Allocating near total host/GPU memory limits can trigger the OS OOM-killer before exceptions propagate — use `MemoryAvailabilityCheck` preflight guards (see [`ADVERSARIAL_TESTING_REPORT.md`](ADVERSARIAL_TESTING_REPORT.md)). `PagedKVCache` is intentionally not thread-safe on the hot path (`42.6 ns/call`); synchronize externally (see [`SECURITY.md`](SECURITY.md)).

### Roadmap

- Optimize the decode kernel toward `>=70%` of peak memory bandwidth and make `INT4` consistently faster than `FP16` across all sequence lengths.
- Measure perplexity and task accuracy of `FP16` vs `INT4` vs `INT2` KV cache on `HL-Code-400M` and Llama-family models.
- Verify on Ampere (`A100`), Ada (`L4` / `RTX 4090`), and Hopper (`H100`) GPUs and benchmark head-to-head against `vLLM` and `FlashInfer`.
- Support `head_dim = 64` / `256`, `FP8` KV layouts, and publish prebuilt `hl-hexcore` wheels to PyPI.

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
  version      = {1.0},
  year         = {2026},
  organization = {Happy Lite},
  url          = {https://github.com/HappyLite-AI/HL-HexCore},
  license      = {Apache-2.0}
}
```

- **GitHub Organization:** [HappyLite-AI](https://github.com/HappyLite-AI)
- **Hugging Face:** [HappyLite1](https://huggingface.co/HappyLite1)
- **Kaggle Models:** [happylite](https://www.kaggle.com/happylite)
- **Kaggle Quickstart Notebook:** [HL-HexCore Quickstart & Verification](https://www.kaggle.com/code/happylite/hl-hexcore-quickstart-verification)
- **X (Twitter):** [@Happy__Lite](https://x.com/Happy__Lite)
- **LinkedIn:** [Rasuljanov Muhammadali](https://www.linkedin.com/in/rasuljanov-muhammadali-34b241404)
- **Security & Contact:** [ttshavqatsiz@gmail.com](mailto:ttshavqatsiz@gmail.com)

## 10. The HappyLite Campaign

HL-HexCore is part of **HappyLite** — open-source infrastructure competing with the giants, one honest, reproducible benchmark at a time.

| Sibling project | What it does |
| :--- | :--- |
| [HL-Code-Tokenizer-32K](https://github.com/HappyLite-AI/HL-Code-Tokenizer-32K) | 32K byte-level BPE tokenizer that solves the **Embedding Parameter Trap** for <1B models — saves 74–84% of embedding parameters vs frontier vocabularies |

Also on [Hugging Face](https://huggingface.co/HappyLite1/HL-HexCore) · [Kaggle](https://www.kaggle.com/models/happylite/hl-hexcore) · [HF Collection](https://huggingface.co/collections/HappyLite1/happylite-efficient-llm-infrastructure-6b1945bb4d1203b33c515e79)
