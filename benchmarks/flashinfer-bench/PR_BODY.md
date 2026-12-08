# PR body — flashinfer-ai/flashinfer-trace

> Copy this into the PR description when opening the PR against
> https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace
> (fork → copy `solutions/happylite-hexcore/` + `traces/happylite-hexcore/`
> into the fork → open PR).

## Add HL-HexCore solutions for GQA paged decode (ps64 + ps1)

This PR adds two solutions from **HL-HexCore** — a paged, prefix-sharing,
quantized (FP16/INT4/INT2) KV-cache & CUDA paged-attention engine
(C++20/CUDA, Apache-2.0: https://github.com/HappyLite-AI/HL-HexCore).

### Solutions

| Definition | Solution | Mapping to HexCore |
|---|---|---|
| `gqa_paged_decode_h32_kv8_d128_ps64` | `hexcore_paged_decode` | page ≡ block (`block_size=64`), page table ≡ block table |
| `gqa_paged_decode_h32_kv8_d128_ps1` | `hexcore_paged_decode_ps1` | `block_size=1`, packed arena slot per token |

Both call `hexcore.cuda._hexcore_cuda.paged_attention_decode` for the attention
output; `lse` (2-based) is computed with a torch log-sum-exp pass because the
HexCore kernel does not emit `lse` yet (tracked on our roadmap — adding it
in-kernel removes that overhead).

### Validation

- Public validation run (Tesla T4, PASS/FAIL per definition):
  https://www.kaggle.com/code/happylite/hl-hexcore-flashinfer-bench-validation
- Traces in this PR were produced by that run (`flashinfer-bench run --save-results`).

### Honest notes

- First submission: we expect `fast_0.95 ≈ 0` versus tuned kernels for now
  (DRAM-bandwidth utilization 8–17 % vs 70 %+); correctness is the priority
  and we will iterate if any numerical tolerance fails.
- Kernel accumulates in fp16 (Definition inputs are bf16, cast losslessly);
  the reference accumulates in fp32.

CC maintainers — happy to adjust naming/layout to match the schema.
