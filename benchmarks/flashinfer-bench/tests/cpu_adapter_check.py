"""CPU validation of the FlashInfer-Bench solution adapters (no GPU needed).

Runs each solution's `main.py::run` against the Definition's own `reference`
on synthetic workloads, with the CUDA kernel replaced by a faithful CPU
emulator of `hexcore.cuda._hexcore_cuda.paged_attention_decode` (same arena
layout, block table, seq_num_tokens semantics, partial-last-block handling).

What this proves: adapter logic (arena packing, block_ids mapping, token
counts, bf16/fp16 conversions, 2-based lse) matches the Definition contract.
The real CUDA kernel itself is covered separately by
`tests/python/test_torch_ext_cuda.py` + `tests/cuda/test_attention_fuzz`
(both PASSED on T4 — see tests/cuda/results/colab_t4_*).

Usage:  python benchmarks/flashinfer-bench/tests/cpu_adapter_check.py
"""

import json
import math
import pathlib
import sys
import types

import torch

REPO = pathlib.Path(__file__).resolve().parents[3]
TRACE = pathlib.Path(__file__).resolve().parents[2] / "flashinfer-trace-check"
SOLUTIONS = pathlib.Path(__file__).resolve().parents[1] / "solutions"

OUT_ATOL = 0.03   # bf16 final-rounding differences vs the f32 reference
LSE_ATOL = 5e-3   # both sides f32; only op-order differences


# ---------------------------------------------------------------- emulator
def _make_stub():
    """Fake `hexcore.cuda._hexcore_cuda` implementing the kernel contract on CPU."""
    ext = types.ModuleType("hexcore.cuda._hexcore_cuda")

    def paged_attention_decode(
        q, out, kv_arena, block_ids, seq_num_tokens, seq_indices,
        bytes_per_block, layer_head_stride, layer, num_layers, num_kv_heads,
        block_size, quant_group_size, precision, scale,
    ):
        assert precision == "fp16"
        assert layer_head_stride == block_size * q.shape[-1] * 2
        S, Hq, D = q.shape
        ratio = Hq // num_kv_heads
        planes = num_layers * num_kv_heads * 2
        assert bytes_per_block % 16 == 0
        num_phys = kv_arena.numel() // (planes * block_size * D * 2)  # numel = bytes
        assert num_phys * planes * block_size * D * 2 == kv_arena.numel()
        a = kv_arena.view(torch.float16).view(num_phys, planes, block_size, D)
        hq_idx = torch.arange(Hq) // ratio            # kv head per q head
        for i in seq_indices.tolist():
            T = int(seq_num_tokens[i])
            if T == 0:
                out[i].zero_()                        # kernel: write_zero_output
                continue
            t = torch.arange(T)
            phys = block_ids[i][t // block_size]      # [T]
            off = t % block_size                      # [T]
            kp = (layer * num_kv_heads + torch.arange(num_kv_heads)) * 2
            vp = kp + 1
            k_tok = a[phys[:, None], kp[None, :], off[:, None]]   # [T, kv, D]
            v_tok = a[phys[:, None], vp[None, :], off[:, None]]
            K = k_tok[:, hq_idx, :].transpose(0, 1).float()       # [Hq, T, D]
            V = v_tok[:, hq_idx, :].transpose(0, 1).float()
            logits = torch.einsum("hd,htd->ht", q[i].float(), K) * scale
            attn = torch.softmax(logits, dim=-1)
            out[i] = torch.einsum("ht,htd->hd", attn, V).to(torch.float16)
        return None

    ext.paged_attention_decode = paged_attention_decode
    hexcore = types.ModuleType("hexcore")
    cuda = types.ModuleType("hexcore.cuda")
    cuda._hexcore_cuda = ext
    hexcore.cuda = cuda
    return {
        "hexcore": hexcore,
        "hexcore.cuda": cuda,
        "hexcore.cuda._hexcore_cuda": ext,
    }


def load_solution(path):
    doc = json.loads(path.read_text())
    saved = {k: sys.modules.get(k) for k in list(sys.modules) if k.startswith("hexcore")}
    sys.modules.update(_make_stub())
    try:
        ns = {}
        exec(compile(doc["sources"][0]["content"], "main.py", "exec"), ns)
        return doc, ns["run"]
    finally:
        for k in [k for k in sys.modules if k.startswith("hexcore")]:
            del sys.modules[k]
        sys.modules.update(saved)


def load_reference(defn_path):
    doc = json.loads(defn_path.read_text())
    ns = {}
    exec(compile(doc["reference"], "reference.py", "exec"), ns)
    return doc, ns["run"]


# ---------------------------------------------------------------- workloads
def ps64_workload(seed=0):
    g = torch.Generator().manual_seed(seed)
    lens_pages = [2, 1, 4, 0, 3]            # seq2 empty; others partial/full
    last_len = [64, 17, 64, 0, 33]
    batch = len(lens_pages)
    total = sum(lens_pages)
    P = total + 5
    perm = torch.randperm(P, generator=g, dtype=torch.int32)
    kv_indices = perm[:total].contiguous()
    indptr = torch.zeros(batch + 1, dtype=torch.int32)
    indptr[1:] = torch.cumsum(torch.tensor(lens_pages, dtype=torch.int32), 0)
    q = (torch.randn(batch, 32, 128, generator=g) * 0.5).to(torch.bfloat16)
    k = (torch.randn(P, 64, 8, 128, generator=g) * 0.2).to(torch.bfloat16)
    v = (torch.randn(P, 64, 8, 128, generator=g) * 0.2).to(torch.bfloat16)
    scale = 1.0 / math.sqrt(128)
    return dict(q=q, k_cache=k, v_cache=v, kv_indptr=indptr,
                kv_indices=kv_indices,
                kv_last_page_len=torch.tensor(last_len, dtype=torch.int32),
                sm_scale=scale)


def ps64_random(seed):
    g = torch.Generator().manual_seed(seed)
    batch = int(torch.randint(1, 7, (1,), generator=g))
    lens_pages = [int(torch.randint(0, 9, (1,), generator=g)) for _ in range(batch)]
    if sum(lens_pages) == 0:
        lens_pages[0] = 2
    last_len = [int(torch.randint(1, 65, (1,), generator=g)) if lp > 0 else 0
                for lp in lens_pages]
    total = sum(lens_pages)
    P = total + 4
    kv_indices = torch.randperm(P, generator=g, dtype=torch.int32)[:total].contiguous()
    indptr = torch.zeros(batch + 1, dtype=torch.int32)
    indptr[1:] = torch.cumsum(torch.tensor(lens_pages, dtype=torch.int32), 0)
    q = (torch.randn(batch, 32, 128, generator=g) * 0.5).to(torch.bfloat16)
    k = (torch.randn(P, 64, 8, 128, generator=g) * 0.2).to(torch.bfloat16)
    v = (torch.randn(P, 64, 8, 128, generator=g) * 0.2).to(torch.bfloat16)
    return dict(q=q, k_cache=k, v_cache=v, kv_indptr=indptr,
                kv_indices=kv_indices,
                kv_last_page_len=torch.tensor(last_len, dtype=torch.int32),
                sm_scale=1.0 / math.sqrt(128))


def ps1_workload(lens_tokens, seed=0):
    g = torch.Generator().manual_seed(seed)
    batch = len(lens_tokens)
    total = sum(lens_tokens)
    P = total + 6
    kv_indices = torch.randperm(P, generator=g, dtype=torch.int32)[:total].contiguous()
    indptr = torch.zeros(batch + 1, dtype=torch.int32)
    indptr[1:] = torch.cumsum(torch.tensor(lens_tokens, dtype=torch.int32), 0)
    q = (torch.randn(batch, 32, 128, generator=g) * 0.5).to(torch.bfloat16)
    k = (torch.randn(P, 1, 8, 128, generator=g) * 0.2).to(torch.bfloat16)
    v = (torch.randn(P, 1, 8, 128, generator=g) * 0.2).to(torch.bfloat16)
    return dict(q=q, k_cache=k, v_cache=v, kv_indptr=indptr,
                kv_indices=kv_indices, sm_scale=1.0 / math.sqrt(128))


# ---------------------------------------------------------------- checks
def compare(name, out_a, lse_a, out_r, lse_r):
    out_err = (out_a.float() - out_r.float()).abs().max().item()
    both_inf = torch.isinf(lse_a) & torch.isinf(lse_r) & (torch.sign(lse_a) == torch.sign(lse_r))
    lse_fin = ~(torch.isinf(lse_a) | torch.isinf(lse_r))
    lse_err = 0.0
    if lse_fin.any():
        lse_err = (lse_a[lse_fin] - lse_r[lse_fin]).abs().max().item()
    inf_mismatch = (torch.isinf(lse_a) != torch.isinf(lse_r)).sum().item()
    ok = out_err <= OUT_ATOL and lse_err <= LSE_ATOL and inf_mismatch == 0
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: out_err={out_err:.5f} "
          f"lse_err={lse_err:.6f} inf_mismatch={inf_mismatch}")
    return ok


def check(defn_name, solution_path, workloads, keys):
    defn_path = TRACE / "definitions" / "gqa_paged" / f"{defn_name}.json"
    _, ref = load_reference(defn_path)
    _, sol = load_solution(solution_path)
    print(f"== {defn_name}  <-  {solution_path.name}")
    allok = True
    for wname, wl in workloads:
        out_r, lse_r = ref(**wl)
        out_a, lse_a = sol(**wl)
        allok &= compare(wname, out_a, lse_a, out_r, lse_r)
    return allok


def main():
    if not TRACE.exists():
        sys.exit(f"clone the dataset first: GIT_LFS_SKIP_SMUDGE=1 git clone "
                 f"https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace {TRACE}")
    ok = True
    ok &= check(
        "gqa_paged_decode_h32_kv8_d128_ps64",
        SOLUTIONS / "happylite-hexcore/gqa_paged/gqa_paged_decode_h32_kv8_d128_ps64/hexcore_paged_decode.json",
        [("fixed-lens+partials", ps64_workload()),
         ("random-1", ps64_random(1)),
         ("random-2", ps64_random(2)),
         ("random-3", ps64_random(3))],
        None,
    )
    ok &= check(
        "gqa_paged_decode_h32_kv8_d128_ps1",
        SOLUTIONS / "happylite-hexcore/gqa_paged/gqa_paged_decode_h32_kv8_d128_ps1/hexcore_paged_decode_ps1.json",
        [("mixed-lens", ps1_workload([1, 15, 16, 17, 100])),
         ("with-empty", ps1_workload([0, 5, 0])),
         ("uniform", ps1_workload([7, 7, 7, 7]))],
        None,
    )
    print("\nRESULT:", "ALL PASS" if ok else "FAILURES PRESENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
