// hexcore/host/kv_cache_config.hpp
//
// CPU-side (Stage 1) mirror of the byte-layout math defined in
// hexcore/cuda/quant_layout.cuh. This file intentionally has ZERO CUDA
// dependency (no cuda_runtime.h, no __host__/__device__ decorations) so
// it can be compiled and unit-tested on any machine, including ones
// without a GPU or the CUDA toolkit installed.
//
// WHY THIS FILE EXISTS
// ---------------------
// quant_layout.cuh's header comment flagged an unresolved risk: the
// GPU-side packed layout (bytes_per_token_vector, group counts, etc.)
// was designed to match a CPU-side `PagedKVCache` / `AttentionKernelLayout`
// but had NOT been diffed byte-for-byte against it. That CPU-side type
// didn't exist yet anywhere in this repo -- so there was nothing to
// actually diff against, and no way to catch a mismatch except by
// finding corrupted attention output at runtime on a real GPU.
//
// This file is that CPU-side type. `KVCacheConfig::bytes_per_token_vector()`
// below is written independently (different code, same math) from the
// CUDA version in quant_layout.cuh. `tests/host/test_layout_consistency.cpp`
// cross-checks the two against each other for every (precision, head_dim,
// group_size) combination HexCore is expected to deploy with. If someone
// changes the padding/alignment/metadata math on one side and not the
// other, that test fails loudly at build time instead of silently
// corrupting KV-cache memory on a GPU at 2am.
//
// INTEGRATION NOTE: when this is wired into the real CUDA build, add
// `static_assert`-based (or launch-time) checks in
// hexcore/cuda/quant_layout.cuh that call into this header's constexpr
// functions and compare against `hexcore::cuda::bytes_per_token_vector`
// for every configuration used at startup. See
// tests/host/test_layout_consistency.cpp for the reference comparison
// this file was built to support.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace hexcore::host {

// Mirrors hexcore::cuda::KVPrecision. Kept as a separate enum (not a
// shared header) deliberately: the whole point of this file is to be
// independently-derived so the consistency test has teeth. If both
// sides included one shared enum/header, a bug in that shared header
// would silently pass the cross-check.
enum class KVPrecision : int32_t {
    FP16 = 0,
    INT4 = 1,
    INT2 = 2,
};

constexpr int kMaxQuantGroupSize = 32;

inline int bits_for_precision(KVPrecision p) {
    // Named per-precision bit-widths rather than bare literals in the
    // switch -- these are fixed by each format's definition (FP16 is
    // always 16 bits; INT4/INT2 are named for their bit width), not
    // arbitrary tuning constants.
    constexpr int kFp16Bits = 16;
    constexpr int kInt4Bits = 4;
    constexpr int kInt2Bits = 2;
    switch (p) {
        case KVPrecision::INT4: return kInt4Bits;
        case KVPrecision::INT2: return kInt2Bits;
        case KVPrecision::FP16: return kFp16Bits;
    }
    throw std::invalid_argument("unknown KVPrecision");
}

constexpr size_t round_up_16(size_t n) {
    constexpr size_t kByteAlignment = 16;
    return (n + (kByteAlignment - 1)) & ~(kByteAlignment - 1);
}

// Computes ceil(num_tokens / block_size) WITHOUT signed integer
// overflow, even when num_tokens is near INT32_MAX.
//
// FOUND BY ADVERSARIAL TESTING: the naive expression
// `(num_tokens + block_size - 1) / block_size`, evaluated in int32_t,
// overflows (undefined behavior, confirmed by UBSan) for
// num_tokens close to INT32_MAX -- e.g. num_tokens = 2147483642,
// block_size = 16 overflows by 10 before the division even happens.
// In practice (two's-complement wraparound, which is what real
// hardware does even though the standard calls it UB) this silently
// produces a wrong -- often far too small, sometimes negative --
// block count, which would lead to UNDER-allocation: the caller
// believes it owns enough physical blocks when it doesn't, which is
// exactly the kind of bug that turns into an out-of-bounds write once
// real KV data is attached on the GPU side. This helper is the fix:
// do the arithmetic in int64_t (which cannot overflow for any
// int32_t input) and explicitly reject results that wouldn't fit back
// in int32_t, rather than silently wrapping.
inline int32_t safe_blocks_needed(int32_t num_tokens, int32_t block_size) {
    if (num_tokens < 0) {
        throw std::invalid_argument(
            "safe_blocks_needed: num_tokens must not be negative, got " +
            std::to_string(num_tokens));
    }
    if (block_size <= 0) {
        throw std::invalid_argument("safe_blocks_needed: block_size must be positive");
    }
    // int64_t is safe here: num_tokens and block_size are each bounded
    // by INT32_MAX, so their sum is at most ~2^32, far under int64_t's
    // range -- no overflow is possible in this line, unlike the int32_t
    // version above.
    const int64_t needed =
        (static_cast<int64_t>(num_tokens) + block_size - 1) / block_size;
    if (needed > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument(
            "safe_blocks_needed: num_tokens=" + std::to_string(num_tokens) +
            " would require " + std::to_string(needed) +
            " blocks, which overflows int32_t. This is not a realistic KV-cache "
            "size and almost certainly indicates a bug or adversarial input "
            "upstream -- rejecting rather than silently wrapping.");
    }
    return static_cast<int32_t>(needed);
}

// Throws std::invalid_argument with a descriptive message on any
// invalid configuration, instead of the bool+out-param style used on
// the CUDA side (device code can't throw, host allocation code can and
// should fail loudly).
inline void validate_quant_layout(KVPrecision precision, int head_dim, int group_size) {
    if (head_dim <= 0) {
        throw std::invalid_argument("head_dim must be positive, got " + std::to_string(head_dim));
    }
    if (precision == KVPrecision::FP16) return;
    if (group_size <= 0 || group_size > kMaxQuantGroupSize) {
        throw std::invalid_argument(
            "group_size must be in (0, " + std::to_string(kMaxQuantGroupSize) +
            "], got " + std::to_string(group_size));
    }
    if ((group_size & (group_size - 1)) != 0) {
        throw std::invalid_argument(
            "group_size must be a power of two (required by the GPU warp-shuffle "
            "min/max reduction), got " + std::to_string(group_size));
    }
    if (head_dim % group_size != 0) {
        throw std::invalid_argument(
            "head_dim (" + std::to_string(head_dim) + ") must be divisible by "
            "group_size (" + std::to_string(group_size) + ")");
    }
}

inline size_t packed_bytes_per_vector(KVPrecision precision, int head_dim) {
    if (precision == KVPrecision::FP16) {
        return round_up_16(static_cast<size_t>(head_dim) * sizeof(uint16_t)); // __half == 2 bytes
    }
    const int bits = bits_for_precision(precision);
    const size_t total_bits = static_cast<size_t>(head_dim) * static_cast<size_t>(bits);
    const size_t raw_bytes = (total_bits + 7) / 8;
    return round_up_16(raw_bytes);
}

inline size_t meta_bytes_per_vector(KVPrecision precision, int head_dim, int group_size) {
    if (precision == KVPrecision::FP16) return 0;
    const int groups = head_dim / group_size;
    return static_cast<size_t>(groups) * 2 * sizeof(float);
}

inline size_t bytes_per_token_vector(KVPrecision precision, int head_dim, int group_size) {
    const size_t packed = packed_bytes_per_vector(precision, head_dim);
    const size_t meta = meta_bytes_per_vector(precision, head_dim, group_size);
    return round_up_16(packed + meta);
}

/// Reasonable starting-point defaults for KVCacheConfig's fields --
/// named here (rather than left as bare literals in the struct
/// definition below) so their intent is documented once and reused,
/// not because callers are expected to leave them unset: every field
/// below is commonly overridden per model/deployment (see any
/// tests/host/test_*.cpp for real usage setting these explicitly).
constexpr int kDefaultHeadDim = 128;
constexpr int kDefaultGroupSize = 32;   // ignored for FP16
constexpr int kDefaultBlockSize = 16;    // tokens per physical block

/// Full configuration for one HexCore KV-cache instance. This is the
/// "Stage 1" type quant_layout.cuh's comment referred to as not yet
/// existing. It owns the arena sizing math; PagedKVCache (below, in
/// paged_kv_cache.hpp) owns block allocation on top of it.
struct KVCacheConfig {
    KVPrecision precision = KVPrecision::FP16;
    int head_dim = kDefaultHeadDim;
    int group_size = kDefaultGroupSize;      // ignored for FP16
    int num_layers = 0;
    int num_kv_heads = 0;
    int block_size = kDefaultBlockSize;      // tokens per physical block

    // Opt-in (default false -- zero behavior change for existing
    // callers). When true, PagedKVCache keeps recently-freed blocks
    // in an LRU-ordered evictable pool instead of immediately
    // returning them to the plain free list:
    //   - allocate_block() draws from the evictable pool (reclaiming
    //     the LEAST recently freed block) only once the true free
    //     list is exhausted, rather than failing/OOM-ing immediately.
    //   - share_block() can "revive" a block still sitting in the
    //     evictable pool (refcount was 0 but the block hasn't been
    //     reclaimed by another allocation yet) instead of throwing
    //     HexcoreInvalidBlockException -- this is the mechanism that
    //     lets a NEW sequence reuse a block from a sequence that
    //     already ended, extending prefix-cache-style reuse beyond a
    //     single sequence's lifetime.
    // See PagedKVCache's class-level doc comment and
    // ADVERSARIAL_TESTING_REPORT.md for the full design writeup and
    // the exact behavior-change note on share_block().
    bool enable_lru_eviction = false;

    // Opt-in (default 0.0 = disabled -- zero behavior change for
    // existing callers). Fraction in [0.0, 1.0) of num_phys_blocks
    // to reserve as a safety margin against thrashing: when set, e.g.
    // to 0.05 (5%), PagedKVCache::has_admission_headroom() reports
    // false once free capacity (including the LRU-evictable pool, if
    // enabled) drops to or below that fraction of total capacity.
    //
    // ADVISORY ONLY -- does NOT block grow_sequence()/allocate_block()
    // itself. This is deliberate: refusing to grow an
    // ALREADY-RUNNING sequence because of a watermark would stall an
    // in-flight request, which is worse than the thrashing the
    // watermark exists to prevent. The intended caller is a
    // higher-level scheduler deciding whether to admit a BRAND NEW
    // sequence -- check has_admission_headroom() before calling
    // begin_sequence() for a new request; keep growing existing
    // sequences unconditionally regardless of the watermark.
    double admission_watermark_fraction = 0.0;

    void validate() const {
        validate_quant_layout(precision, head_dim, group_size);
        if (num_layers <= 0) throw std::invalid_argument("num_layers must be positive");
        if (num_kv_heads <= 0) throw std::invalid_argument("num_kv_heads must be positive");
        if (block_size <= 0) throw std::invalid_argument("block_size must be positive");
        if (admission_watermark_fraction < 0.0 || admission_watermark_fraction >= 1.0) {
            throw std::invalid_argument(
                "admission_watermark_fraction must be in [0.0, 1.0) -- 0.0 disables it; "
                "1.0 or above would mean 'never admit new work', which is never useful "
                "here and is almost certainly a caller bug (e.g. an accidental percentage "
                "vs. fraction mixup -- 5% is 0.05, not 5.0)");
        }
    }

    size_t bytes_per_token_vector() const {
        return hexcore::host::bytes_per_token_vector(precision, head_dim, group_size);
    }

    // Bytes for one (layer, kv_head, K-or-V) plane within a physical
    // block, i.e. block_size consecutive token vectors.
    size_t layer_head_stride() const {
        return static_cast<size_t>(block_size) * bytes_per_token_vector();
    }

    // Total bytes for one physical block: num_layers * num_kv_heads * 2 (K and V) planes.
    size_t bytes_per_block() const {
        return static_cast<size_t>(num_layers) * num_kv_heads * 2 * layer_head_stride();
    }
};

} // namespace hexcore::host
