"""tests/python/test_torch_ext_cuda.py

GPU smoke + correctness test for the torch extension (hexcore.cuda), FP16 path, against a
plain PyTorch reference computed on the same (unpaged) K/V.

Skipped when there is no CUDA GPU or the extension is not built. Set
HEXCORE_REQUIRE_CUDA_EXT=1 to turn those skips into FAILURES (used by tools/full_check.py).
"""
import math
import os

import pytest

torch = pytest.importorskip("torch")

REQUIRE = os.environ.get("HEXCORE_REQUIRE_CUDA_EXT") == "1"
HD = 128


def _skip_or_fail(msg):
    if REQUIRE:
        pytest.fail(msg)
    pytest.skip(msg)


@pytest.fixture(scope="module")
def ext():
    if not torch.cuda.is_available():
        _skip_or_fail("no CUDA GPU visible to torch")
    try:
        from hexcore.cuda import _hexcore_cuda as module
    except ImportError as exc:
        _skip_or_fail(f"hexcore.cuda extension not built: {exc}")
    return module


class World:
    """Paged FP16 KV arena + the unpaged K/V it was built from."""

    def __init__(self, lens, num_layers=2, layer=1, num_kv=2, num_q=8, bs=16, max_blocks=7, seed=0):
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.lens, self.layer, self.num_layers = lens, layer, num_layers
        self.num_kv, self.num_q, self.bs, self.max_blocks = num_kv, num_q, bs, max_blocks
        S = len(lens)
        self.S = S
        self.stride = bs * HD * 2                        # bytes per (layer, head, K|V) plane
        self.planes = num_layers * num_kv * 2
        self.bytes_per_block = self.planes * self.stride
        num_phys = S * max_blocks
        perm = torch.randperm(num_phys, generator=g, dtype=torch.int32)
        self.block_ids = perm.view(S, max_blocks).contiguous()
        arena = torch.zeros(num_phys * self.bytes_per_block, dtype=torch.uint8)
        arena4 = arena.view(torch.float16).view(num_phys, self.planes, bs, HD)
        T = max_blocks * bs
        # kv[s][h][0|1] : [T, HD] fp16 values (exactly what the arena stores)
        self.kv = {}
        for s in range(S):
            for h in range(num_kv):
                for isv in range(2):
                    data = torch.randn(T, HD, generator=g).half()
                    self.kv[(s, h, isv)] = data
                    plane = (layer * num_kv + h) * 2 + isv
                    for lb in range(max_blocks):
                        arena4[int(self.block_ids[s, lb]), plane] = data[lb * bs:(lb + 1) * bs]
        self.arena = arena.cuda()
        self.q = torch.randn(S, num_q, HD, generator=g).half().cuda()
        self.ntok = torch.tensor(lens, dtype=torch.int32).cuda()
        self.block_ids = self.block_ids.cuda()

    def run(self, ext, seq_indices=None):
        out = torch.full_like(self.q, float("nan"))
        idx = torch.arange(self.S, dtype=torch.int32) if seq_indices is None else torch.tensor(seq_indices, dtype=torch.int32)
        ext.paged_attention_decode(
            self.q, out, self.arena, self.block_ids, self.ntok, idx.cuda(),
            self.bytes_per_block, self.stride, self.layer, self.num_layers, self.num_kv,
            self.bs, 32, "fp16", 1.0 / math.sqrt(HD))
        torch.cuda.synchronize()
        return out

    def reference(self, s, length):
        qh_per_kv = self.num_q // self.num_kv
        res = torch.empty(self.num_q, HD)
        for qh in range(self.num_q):
            h = qh // qh_per_kv
            K = self.kv[(s, h, 0)][:length].float()
            V = self.kv[(s, h, 1)][:length].float()
            att = torch.softmax((K @ self.q[s, qh].float().cpu()) / math.sqrt(HD), dim=0)
            res[qh] = att @ V
        return res


def _max_err(world, out, rows, lens):
    err = 0.0
    for s, length in zip(rows, lens):
        err = max(err, float((out[s].float().cpu() - world.reference(s, length)).abs().max()))
    return err


def test_fp16_decode_matches_reference(ext):
    w = World([1, 15, 16, 17, 100])
    out = w.run(ext)
    assert torch.isfinite(out).all()
    assert _max_err(w, out, range(5), w.lens) < 2e-2


def test_seq_indices_permutation(ext):
    w = World([5, 40, 100], seed=1)
    out = w.run(ext, seq_indices=[2, 0, 1])
    assert _max_err(w, out, range(3), w.lens) < 2e-2


def test_subset_of_sequences_leaves_other_rows_untouched(ext):
    w = World([5, 40, 100], seed=2)
    out = w.run(ext, seq_indices=[1])        # only sequence slot 1 is active
    assert _max_err(w, out, [1], [40]) < 2e-2
    assert torch.isnan(out[0]).all() and torch.isnan(out[2]).all()   # untouched rows keep the NaN poison


def test_rejects_bad_inputs(ext):
    w = World([5, 40], seed=3)
    good = dict(bytes_per_block=w.bytes_per_block, layer_head_stride=w.stride, layer=w.layer,
                num_layers=w.num_layers, num_kv_heads=w.num_kv, block_size=w.bs,
                quant_group_size=32, precision="fp16", softmax_scale=1.0 / math.sqrt(HD))
    idx = torch.arange(2, dtype=torch.int32).cuda()

    def call(**over):
        args = dict(q=w.q, out=torch.empty_like(w.q), kv_arena=w.arena, block_ids=w.block_ids,
                    seq_num_tokens=w.ntok, seq_indices=idx, **good)
        args.update(over)
        ext.paged_attention_decode(**args)

    call()                                                      # sanity: valid call works
    with pytest.raises(RuntimeError):
        call(precision="fp8")                                   # unknown precision
    with pytest.raises(RuntimeError):
        call(q=w.q.float())                                     # wrong dtype
    with pytest.raises(RuntimeError):
        call(q=w.q.cpu())                                       # not a CUDA tensor
    with pytest.raises(RuntimeError):
        call(seq_num_tokens=w.ntok[:1])                         # row-count mismatch
    with pytest.raises(RuntimeError):
        call(layer=w.num_layers)                                # layer out of range (kernel launcher rejects)
    with pytest.raises(RuntimeError):
        call(softmax_scale=0.0)                                 # invalid scale
