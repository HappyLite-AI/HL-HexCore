# HL-HexCore @ FlashInfer-Bench — submission package

Target: the public **FlashInfer-Bench** leaderboard
([leaderboard](https://bench.flashinfer.ai/) ·
[blog](https://flashinfer.ai/2025/10/21/flashinfer-bench.html) ·
[trace dataset](https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace)).

Two solutions are packaged here, both for the GQA paged-decode Definitions that
match HL-HexCore's own benchmark shape (32 q-heads / 8 kv-heads / head_dim 128 —
Llama-3-8B class):

| Solution file | Definition | Page size | Mapping to HexCore |
|---|---|---|---|
| `solutions/happylite-hexcore/gqa_paged/gqa_paged_decode_h32_kv8_d128_ps64/hexcore_paged_decode.json` | `gqa_paged_decode_h32_kv8_d128_ps64` | 64 | page ≡ block (`block_size=64`), page table ≡ block table |
| `solutions/happylite-hexcore/gqa_paged/gqa_paged_decode_h32_kv8_d128_ps1/hexcore_paged_decode_ps1.json` | `gqa_paged_decode_h32_kv8_d128_ps1` | 1 | `block_size=1`, packed arena slot per token |

Both call `hexcore.cuda._hexcore_cuda.paged_attention_decode` for the attention
output and a torch log-sum-exp pass for `lse` (the HexCore kernel does not emit
`lse` yet — tracked as a roadmap item; adding it in-kernel will remove that
overhead).

## Prerequisites (any CUDA GPU, T4 or better)

```bash
pip install flashinfer-bench safetensors
pip install 'hl-hexcore[cuda]'      # or build the torch ext from source:
                                    # see hexcore/cuda/BUILD_AND_TEST.md
python -c "from hexcore.cuda import _hexcore_cuda; print('ext OK')"
nvidia-smi                          # sanity: GPU visible
```

> Arch note: HL-HexCore kernels are verified on **sm_75 (Tesla T4)** and compile
> cleanly on sm_80/89/90. The leaderboard's evaluation devices are newer — if the
> wheel's PTX does not cover the eval GPU, build from source with
> `-DCMAKE_CUDA_ARCHITECTURES=<arch>` first.

## Validate (run on a GPU machine)

```bash
./validate.sh                       # clones the trace dataset, installs our
                                    # solutions, runs only our 2 solutions on
                                    # only our 2 definitions
```

The script ends with a PASS/FAIL line per `(definition, solution)` — statuses come
straight from the benchmarker: `PASSED` (numerics within tolerance) vs
`INCORRECT_NUMERICAL` / `RUNTIME_ERROR` / `COMPILE_ERROR`.

Expected first-run caveats (honest):

* **Tolerance** — HexCore's kernel computes in fp16 (Definition inputs are bf16,
  cast losslessly); the reference accumulates in fp32. If
  `INCORRECT_NUMERICAL`, relax nothing — instead check
  `tests/cuda/results/` for the kernel's measured error envelope and open an
  issue here if the gap is real.
* **Speed** — `lse` runs outside the kernel and the packed arena is built once
  per input set (memoized, mutation-safe). Even so, first submissions are
  expected to land **below the FlashInfer baseline** until (a) in-kernel `lse`
  and (b) the bandwidth-optimization roadmap land (8–17 % DRAM util today vs
  70 %+ for tuned kernels — see `docs/`).
* **Hardware** — validate on T4 first (verified), then A100/H100 if available.

## Submit

There is no upload subcommand in `flashinfer-bench` yet (`--hub` is
`NotImplementedError`). The dataset accepts solutions as repo content, so:

1. Run `./validate.sh` and keep the output (screenshots/log).
2. Fork <https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace>.
3. Copy `solutions/happylite-hexcore/` into the fork's `solutions/` directory.
4. Open a PR with the validation log attached; CC the maintainers.
5. Also post in **Slack `#flashinfer-bench`**
   ([invite link](https://join.slack.com/t/flashinfer/shared_invite/zt-379wct3hc-D5jR~1ZKQcU00WHsXhgvtA))
   — that is the channel the leaderboard work happens in.

Scoring: per-Definition speedup vs reference (`fast_p`), leaderboard ranked by
`fast_0.95` (p95-normalized), correctness first — a solution that fails
numerics scores nothing.
