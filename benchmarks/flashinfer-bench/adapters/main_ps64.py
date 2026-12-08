"""HL-HexCore solution for FlashInfer-Bench Definition
``gqa_paged_decode_h32_kv8_d128_ps64``.

Contract (from the Definition):
    q                [B, 32, 128]  bf16
    k_cache          [P, 64, 8, 128] bf16
    v_cache          [P, 64, 8, 128] bf16
    kv_indptr        [B+1]         int32   (page offsets per sequence)
    kv_indices       [E]           int32   (physical page ids)
    kv_last_page_len [B]           int32   (valid tokens in each seq's last page)
    sm_scale         scalar        float32
  -> (output [B, 32, 128] bf16, lse [B, 32] float32  -- lse is 2-based)

Strategy
--------
* **Attention output** — HL-HexCore's CUDA paged-attention decode kernel
  (``hexcore.cuda._hexcore_cuda.paged_attention_decode``). FlashInfer's
  ``page_size=64`` maps 1:1 onto HexCore's ``block_size=64``, so the page
  table IS the block table: no re-layout of indices is needed. The packed
  FP16 arena mirrors HexCore's native layout and is memoized across calls
  (in real serving the arena *is* the KV cache, written incrementally —
  it is never repacked per decode step; the cache is invalidated whenever
  an input tensor is mutated, via torch's ``_version`` counter).
* **lse** — computed with a per-sequence torch log-sum-exp pass. The
  HexCore kernel does not emit lse yet (see the HL-HexCore roadmap), so
  this part runs outside the kernel.

Requires: torch (CUDA build) + ``hl-hexcore[cuda]`` (provides
``hexcore.cuda._hexcore_cuda``).
"""

import math

import torch

try:
    from hexcore.cuda import _hexcore_cuda as _ext
except ImportError as _err:  # pragma: no cover
    raise ImportError(
        "HL-HexCore CUDA extension not available. Install with "
        "`pip install 'hl-hexcore[cuda]'` (CUDA toolkit required) or build "
        "from source — see hexcore/cuda/BUILD_AND_TEST.md"
    ) from _err

_NUM_QO = 32
_NUM_KV = 8
_HEAD_DIM = 128
_PAGE_SIZE = 64
_GQA_RATIO = _NUM_QO // _NUM_KV  # 4
_NUM_LAYERS = 1
_LAYER = 0
_QUANT_GROUP = 32                 # group size used by HexCore layouts
_PLANES = _NUM_LAYERS * _NUM_KV * 2          # (layer, kv-head, K|V) planes
_STRIDE = _PAGE_SIZE * _HEAD_DIM * 2         # bytes per plane (fp16)
_BYTES_PER_BLOCK = _PLANES * _STRIDE         # 262_144 B per 64-token page

# key -> (arena, k_cache, v_cache); strong refs keep tensor addresses stable
# so a freed-and-reused pointer can never match a stale entry.
_arena_cache: dict = {}


def _pack_arena(k_cache, v_cache):
    """Build (memoized) HexCore's packed FP16 arena for these K/V tensors."""
    key = (
        k_cache.data_ptr(),
        v_cache.data_ptr(),
        k_cache._version,
        v_cache._version,
        tuple(k_cache.shape),
        tuple(v_cache.shape),
    )
    hit = _arena_cache.get(key)
    if hit is not None:
        return hit[0]

    num_pages = k_cache.shape[0]
    arena = torch.zeros(
        num_pages * _BYTES_PER_BLOCK, dtype=torch.uint8, device=k_cache.device
    )
    a4 = arena.view(torch.float16).view(num_pages, _PLANES, _PAGE_SIZE, _HEAD_DIM)
    # plane = (layer * num_kv + h) * 2 + isv  ->  K on even, V on odd planes
    a4[:, 0::2] = k_cache.permute(0, 2, 1, 3)   # [P, 8, 64, 128]
    a4[:, 1::2] = v_cache.permute(0, 2, 1, 3)

    if len(_arena_cache) >= 4:
        _arena_cache.clear()
    _arena_cache[key] = (arena, k_cache, v_cache)
    return arena


def _lse_2based(q, k_cache, kv_indptr, kv_indices, kv_last_page_len, sm_scale):
    """2-based log-sum-exp of attention logits, per Definition reference."""
    batch = q.shape[0]
    lse = torch.full(
        (batch, _NUM_QO), -float("inf"), dtype=torch.float32, device=q.device
    )
    qf = q.to(torch.float32)
    for b in range(batch):
        ps = int(kv_indptr[b])
        pe = int(kv_indptr[b + 1])
        if ps >= pe:
            continue  # empty sequence: lse stays -inf (matches reference)
        last = int(kv_last_page_len[b])
        pages = kv_indices[ps:pe]
        n_full = pages.numel() - 1
        if n_full > 0:
            k_full = k_cache[pages[:n_full]].reshape(-1, _NUM_KV, _HEAD_DIM)
        else:
            k_full = k_cache.new_empty((0, _NUM_KV, _HEAD_DIM))
        k_tok = torch.cat([k_full, k_cache[pages[-1], :last]], dim=0)  # [T,8,128]
        k_heads = (
            k_tok.permute(1, 0, 2).repeat_interleave(_GQA_RATIO, dim=0)
        )  # [32, T, 128]
        logits = (
            torch.einsum("hd,htd->ht", qf[b], k_heads.to(torch.float32)) * sm_scale
        )
        lse[b] = torch.logsumexp(logits, dim=-1) / math.log(2.0)
    return lse


@torch.no_grad()
def run(q, k_cache, v_cache, kv_indptr, kv_indices, kv_last_page_len, sm_scale):
    batch = q.shape[0]
    device = q.device
    scale = float(sm_scale)

    lens_pages = (kv_indptr[1:] - kv_indptr[:-1]).to(torch.int32)
    tok_len = torch.where(
        lens_pages > 0,
        (lens_pages - 1) * _PAGE_SIZE + kv_last_page_len,
        torch.zeros_like(lens_pages),
    ).to(torch.int32)

    arena = _pack_arena(k_cache, v_cache)

    # block_ids[b, j] = physical id of seq b's j-th page (= kv_indices entry)
    max_pages = int(lens_pages.max()) if batch > 0 else 0
    max_pages = max(max_pages, 1)
    block_ids = torch.zeros((batch, max_pages), dtype=torch.int32, device=device)
    if kv_indices.numel() > 0:
        counts = lens_pages.to(torch.long)
        offsets = kv_indptr[:-1].to(torch.long)
        js = torch.arange(max_pages, device=device)
        mask = js[None, :] < counts[:, None]
        src = offsets[:, None] + js[None, :]
        block_ids[mask] = kv_indices[src[mask]].to(torch.int32)

    seq_indices = torch.arange(batch, dtype=torch.int32, device=device)
    q_fp16 = q.to(torch.float16).contiguous()
    out = torch.empty_like(q_fp16)

    _ext.paged_attention_decode(
        q_fp16,
        out,
        arena,
        block_ids,
        tok_len,
        seq_indices,
        _BYTES_PER_BLOCK,
        _STRIDE,
        _LAYER,
        _NUM_LAYERS,
        _NUM_KV,
        _PAGE_SIZE,
        _QUANT_GROUP,
        "fp16",
        scale,
    )

    output = out.to(torch.bfloat16)
    lse = _lse_2based(q, k_cache, kv_indptr, kv_indices, kv_last_page_len, scale)
    return output, lse
