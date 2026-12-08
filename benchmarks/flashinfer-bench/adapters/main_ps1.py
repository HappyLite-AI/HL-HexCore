"""HL-HexCore solution for FlashInfer-Bench Definition
``gqa_paged_decode_h32_kv8_d128_ps1``.

Contract (from the Definition):
    q          [B, 32, 128]      bf16
    k_cache    [P, 1, 8, 128]    bf16   (page_size = 1 -> one token per page)
    v_cache    [P, 1, 8, 128]    bf16
    kv_indptr  [B+1]             int32  (token/page offsets per sequence)
    kv_indices [E]               int32  (page ids == token ids)
    sm_scale   scalar            float32
  -> (output [B, 32, 128] bf16, lse [B, 32] float32  -- lse is 2-based)

Strategy
--------
* **Attention output** — HexCore's CUDA decode kernel with ``block_size=1``
  so each FlashInfer page (1 token) is exactly one HexCore block. Sequence
  slot ``b`` owns a contiguous physical range ``[b*T_max, b*T_max+len)``
  inside the packed arena; ``block_ids`` is that mapping and is rebuilt
  each call (tiny — B x T_max int32). The arena itself is memoized and
  invalidated via torch's ``_version`` counters when inputs mutate.
* **lse** — per-sequence torch log-sum-exp pass (the HexCore kernel does
  not emit lse yet).

Requires: torch (CUDA build) + ``hl-hexcore[cuda]``.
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
_PAGE_SIZE = 1
_GQA_RATIO = _NUM_QO // _NUM_KV
_NUM_LAYERS = 1
_LAYER = 0
_QUANT_GROUP = 32
_PLANES = _NUM_LAYERS * _NUM_KV * 2          # 16
_STRIDE = _PAGE_SIZE * _HEAD_DIM * 2         # 256 B per plane
_BYTES_PER_BLOCK = _PLANES * _STRIDE         # 4_096 B per token

# key -> (arena, k_cache, v_cache); strong refs pin tensor addresses.
_arena_cache: dict = {}


def _pack_arena(k_cache, v_cache, kv_indptr, kv_indices, lens_tokens, t_max):
    """Pack K/V into HexCore's arena: seq b token i -> physical block b*T_max+i."""
    key = (
        k_cache.data_ptr(),
        v_cache.data_ptr(),
        kv_indptr.data_ptr(),
        kv_indices.data_ptr(),
        k_cache._version,
        v_cache._version,
        kv_indptr._version,
        kv_indices._version,
        tuple(k_cache.shape),
        tuple(v_cache.shape),
        int(t_max),
    )
    hit = _arena_cache.get(key)
    if hit is not None:
        return hit[0]

    batch = int(kv_indptr.numel() - 1)
    num_phys = max(batch * int(t_max), 1)
    arena = torch.zeros(
        num_phys * _BYTES_PER_BLOCK, dtype=torch.uint8, device=k_cache.device
    )

    total = int(lens_tokens.sum())
    if total > 0:
        a4 = arena.view(torch.float16).view(num_phys, _PLANES, _PAGE_SIZE, _HEAD_DIM)
        offsets = kv_indptr[:-1].to(torch.long)
        counts = lens_tokens.to(torch.long)
        pos = torch.arange(total, device=k_cache.device)
        seq_of = torch.repeat_interleave(
            torch.arange(batch, device=k_cache.device, dtype=torch.long), counts
        )
        within = pos - torch.repeat_interleave(offsets, counts)
        phys = seq_of * int(t_max) + within
        page_of_token = kv_indices.to(torch.long)   # ps1: one page == one token
        k_flat = k_cache.squeeze(1)   # [P, 8, 128]
        v_flat = v_cache.squeeze(1)
        # index_put needs exact dtype match (slice-assign would auto-convert)
        a4[phys, 0::2] = k_flat[page_of_token].to(torch.float16).unsqueeze(2)
        a4[phys, 1::2] = v_flat[page_of_token].to(torch.float16).unsqueeze(2)

    if len(_arena_cache) >= 4:
        _arena_cache.clear()
    _arena_cache[key] = (arena, k_cache, v_cache, kv_indptr, kv_indices)
    return arena


def _lse_2based(q, k_cache, kv_indptr, kv_indices, sm_scale):
    """2-based log-sum-exp of attention logits, per Definition reference."""
    batch = q.shape[0]
    lse = torch.full(
        (batch, _NUM_QO), -float("inf"), dtype=torch.float32, device=q.device
    )
    qf = q.to(torch.float32)
    k_flat = k_cache.squeeze(1)   # [P, 8, 128]
    for b in range(batch):
        ps = int(kv_indptr[b])
        pe = int(kv_indptr[b + 1])
        if ps >= pe:
            continue
        k_tok = k_flat[kv_indices[ps:pe]]              # [T, 8, 128]
        k_heads = k_tok.permute(1, 0, 2).repeat_interleave(_GQA_RATIO, dim=0)
        logits = (
            torch.einsum("hd,htd->ht", qf[b], k_heads.to(torch.float32)) * sm_scale
        )
        lse[b] = torch.logsumexp(logits, dim=-1) / math.log(2.0)
    return lse


@torch.no_grad()
def run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale):
    batch = q.shape[0]
    scale = float(sm_scale)

    lens_tokens = (kv_indptr[1:] - kv_indptr[:-1]).to(torch.int32)
    t_max = int(lens_tokens.max()) if batch > 0 else 0
    t_max = max(t_max, 1)

    arena = _pack_arena(
        k_cache, v_cache, kv_indptr, kv_indices, lens_tokens, t_max
    )

    # block_size=1: logical block id == token position within the sequence,
    # physical block == b*T_max + position (padding rows stay at physical 0).
    block_ids = (
        torch.arange(batch, device=q.device, dtype=torch.int32)[:, None] * t_max
        + torch.arange(t_max, device=q.device, dtype=torch.int32)[None, :]
    )
    seq_indices = torch.arange(batch, dtype=torch.int32, device=q.device)

    q_fp16 = q.to(torch.float16).contiguous()
    out = torch.empty_like(q_fp16)

    _ext.paged_attention_decode(
        q_fp16,
        out,
        arena,
        block_ids,
        lens_tokens,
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
    lse = _lse_2based(q, k_cache, kv_indptr, kv_indices, scale)
    return output, lse
