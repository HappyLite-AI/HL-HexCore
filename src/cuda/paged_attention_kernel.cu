#include "hexcore/cuda/paged_attention_kernel.cuh"
#if defined(__has_include)
#  if __has_include(<cuda_pipeline.h>)
#    include <cuda_pipeline.h>
#  endif
#else
#  include <cuda_pipeline.h>
#endif
#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <cmath>
#include <cstdio>

namespace hexcore::cuda {

namespace {

__device__ __forceinline__ float warp_reduce_sum32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset, 32);
    }
    return v;
}

__device__ __forceinline__ void async_load_tile(
        uint8_t* __restrict__ dst,
        const uint8_t* __restrict__ src,
        size_t n_bytes,
        int tid,
        int nthreads) {
    const int n_uint4 = static_cast<int>(n_bytes / 16);
    uint4* __restrict__ d4 = reinterpret_cast<uint4*>(dst);
    const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src);
    for (int i = tid; i < n_uint4; i += nthreads) {
        __pipeline_memcpy_async(&d4[i], &s4[i], 16);
    }
}

// Shared-memory partition. Softmax running state ({max, sum, acc}) and
// Q now live here instead of per-thread registers -- this is the
// register-reduction change for Phase 2.2: Phase 2.1 kept an array of
// kMaxQueryHeadsPerKVHead={max,sum,acc[4]} live in registers across the
// ENTIRE KV-block loop (146-150 regs/thread measured, 0 spill, but
// ~19% occupancy on sm_80). Moving that persistent state to shared
// memory means the compiler only needs a handful of transient
// registers per token/qh iteration instead of a whole live array,
// independent of qhpg.
//
// K/V tiles are double-buffered ([2] below) for the cp.async pipeline:
// while the CTA computes on buffer `cur`, the async copy engine is
// already filling buffer `nxt` with the next logical block.
struct SmemLayout {
    uint8_t* k[2];
    uint8_t* v[2];
    __half* q;      // [qhpg, head_dim]
    float* s_max;   // index (warp*qhpg + qh)*32 + lane -- stride-1 across lanes, no bank conflicts
    float* s_sum;   // same indexing
    float* s_acc;   // same indexing, *kElemsPerThread
};

__device__ __forceinline__ SmemLayout make_smem_layout(
        uint8_t* __restrict__ base, size_t tile_bytes, int32_t qhpg, int32_t head_dim) {
    SmemLayout L;
    L.k[0] = base;
    L.v[0] = base + tile_bytes;
    L.k[1] = base + 2 * tile_bytes;
    L.v[1] = base + 3 * tile_bytes;

    uint8_t* p = base + 4 * tile_bytes;
    L.q = reinterpret_cast<__half*>(p);
    p += static_cast<size_t>(qhpg) * head_dim * sizeof(__half);
    p = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(p) + 3u) & ~uintptr_t(3));

    L.s_max = reinterpret_cast<float*>(p);
    p += static_cast<size_t>(kWarpsPerCta) * qhpg * 32 * sizeof(float);
    L.s_sum = reinterpret_cast<float*>(p);
    p += static_cast<size_t>(kWarpsPerCta) * qhpg * 32 * sizeof(float);
    L.s_acc = reinterpret_cast<float*>(p);
    return L;
}

size_t compute_shared_mem_bytes(int32_t precision_int, int32_t head_dim, int32_t quant_group_size,
                                 int32_t block_size, int32_t qhpg) {
    const KVPrecision precision = static_cast<KVPrecision>(precision_int);
    const size_t bytes_per_vec = bytes_per_token_vector(precision, head_dim, quant_group_size);
    const size_t tile_bytes = static_cast<size_t>(block_size) * bytes_per_vec;
    size_t total = 4 * tile_bytes;
    total += static_cast<size_t>(qhpg) * head_dim * sizeof(__half);
    total = (total + 3u) & ~size_t(3);
    total += 2ULL * kWarpsPerCta * qhpg * 32 * sizeof(float); // s_max + s_sum
    total += 1ULL * kWarpsPerCta * qhpg * 32 * kElemsPerThread * sizeof(float); // s_acc
    return total;
}

// Unified attention core: both the decode kernel (num_valid_kv_tokens =
// full sequence length) and the chunked-prefill kernel
// (num_valid_kv_tokens = causal position + 1 for this query token) call
// this with pre-offset q_ptr/out_ptr pointing at their (row, kv_head)
// slice. Identical CTA/grid shape family for both -> a scheduler that
// issues alternating prefill-chunk and decode launches on the same
// stream gets ordinary CUDA stream-order execution with no explicit
// host-side sync between them (the "zero-stall interleave" requirement
// is satisfied at the launch-sequencing level, not inside this
// function).
// Writes the all-zero attention output for this (row, kv_head) slice.
// Called by warp 0 only; callers must ensure the whole CTA takes the
// same path (every condition below is CTA-uniform) so that the early
// return never leaves other warps waiting at a barrier.
__device__ __forceinline__ void write_zero_output(__half* __restrict__ out_ptr, int32_t qhpg,
                                                   int32_t head_dim, int warp_id, int lane) {
    if (warp_id != 0) return;
    for (int32_t qh = 0; qh < qhpg; ++qh) {
        #pragma unroll
        for (int e = 0; e < kElemsPerThread; ++e) {
            out_ptr[static_cast<size_t>(qh) * head_dim + lane * kElemsPerThread + e] = __float2half(0.0f);
        }
    }
}

// Split-K ("flash-decoding") partial result layout, per (row, q_head):
//   part_acc[((row*num_q_heads + q_head)*S + split)*head_dim + d]   unnormalised sum_t p_t * v_t[d]
//   part_ml [((row*num_q_heads + q_head)*S + split)*2 + {0,1}]       {running max m, running sum l}
// where p_t = exp(score_t - m). An EMPTY split stores m = -FLT_MAX, l = 0, acc = 0.
struct SplitOut {
    float* part_acc;      // nullptr => not a split launch: write the final fp16 output instead
    float* part_ml;
    int32_t split_idx;
    int32_t num_splits;   // 1 for the legacy single-CTA path
    int32_t row;          // compact row index (blockIdx.x) used to address the workspace
};

__device__ __forceinline__ void write_empty_partial(const SplitOut& so, int32_t kv_head, int32_t qhpg,
                                                    int32_t num_q_heads, int32_t head_dim, int warp_id, int lane) {
    if (warp_id != 0) return;
    for (int32_t qh = 0; qh < qhpg; ++qh) {
        const size_t slot = (static_cast<size_t>(so.row) * num_q_heads + kv_head * qhpg + qh) * so.num_splits + so.split_idx;
        #pragma unroll
        for (int e = 0; e < kElemsPerThread; ++e) so.part_acc[slot * head_dim + lane * kElemsPerThread + e] = 0.0f;
        if (lane == 0) { so.part_ml[slot * 2] = -FLT_MAX; so.part_ml[slot * 2 + 1] = 0.0f; }
    }
}

template <KVPrecision P>
__device__ __forceinline__ void attention_core(
        const __half* __restrict__ q_ptr,
        __half* __restrict__ out_ptr,
        int32_t seq_idx,
        int32_t kv_head,
        int32_t qhpg,
        int32_t num_valid_kv_tokens,
        const PagedAttentionCommonParams& cp,
        uint8_t* __restrict__ smem_raw,
        const SplitOut so) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // DEFENSIVE CLAMP (hardening): never address past the block-table
    // row. A caller bug (e.g. a prefill query_abs_pos beyond the
    // sequence's allocated blocks, or a stale seq_num_tokens) would
    // otherwise read block_ids[] out of bounds and then dereference an
    // arbitrary arena offset. All inputs here are CTA-uniform.
    {
        const int64_t addressable = static_cast<int64_t>(cp.block_table.max_logical_blocks_per_seq) * cp.block_size;
        if (static_cast<int64_t>(num_valid_kv_tokens) > addressable) {
            num_valid_kv_tokens = static_cast<int32_t>(addressable);
        }
    }

    const size_t bytes_per_vec = bytes_per_token_vector(P, cp.head_dim, cp.quant_group_size);
    const size_t tile_bytes = static_cast<size_t>(cp.block_size) * bytes_per_vec;
    SmemLayout L = make_smem_layout(smem_raw, tile_bytes, qhpg, cp.head_dim);

    const int32_t q_elems = qhpg * cp.head_dim;
    for (int32_t i = tid; i < q_elems; i += kThreadsPerCta) L.q[i] = q_ptr[i];

    for (int32_t qh = 0; qh < qhpg; ++qh) {
        const int idx = (warp_id * qhpg + qh) * 32 + lane;
        L.s_max[idx] = -FLT_MAX;
        L.s_sum[idx] = 0.0f;
        #pragma unroll
        for (int e = 0; e < kElemsPerThread; ++e) L.s_acc[idx * kElemsPerThread + e] = 0.0f;
    }
    __syncthreads();

    const bool is_split = (so.part_acc != nullptr);
    // Called only on CTA-uniform conditions (see write_zero_output).
    auto finish_empty = [&]() {
        if (is_split) write_empty_partial(so, kv_head, qhpg, cp.num_q_heads, cp.head_dim, warp_id, lane);
        else          write_zero_output(out_ptr, qhpg, cp.head_dim, warp_id, lane);
    };

    if (num_valid_kv_tokens <= 0) {
        finish_empty();
        return;
    }

    const int32_t total_logical_blocks = (num_valid_kv_tokens + cp.block_size - 1) / cp.block_size;
    // This CTA's contiguous slice of logical blocks. For the legacy path
    // (num_splits == 1) this is the whole sequence, exactly as before.
    const int32_t blocks_per_split = (total_logical_blocks + so.num_splits - 1) / so.num_splits;
    const int32_t lb_begin = so.split_idx * blocks_per_split;
    int32_t num_logical_blocks = min(total_logical_blocks, lb_begin + blocks_per_split);  // exclusive end; may shrink
    if (lb_begin >= num_logical_blocks) {   // this split has no blocks (short sequence)
        finish_empty();
        return;
    }
    const size_t packed_bytes = packed_bytes_per_vector(P, cp.head_dim);
    const size_t k_plane_off = kv_slice_offset(cp.layer, kv_head, false, 0, cp.num_kv_heads, cp.layer_head_stride, bytes_per_vec);
    const size_t v_plane_off = kv_slice_offset(cp.layer, kv_head, true, 0, cp.num_kv_heads, cp.layer_head_stride, bytes_per_vec);

    // NOTE (sm_90 TMA): when cp.kv_arena_tensor_map != nullptr, the box
    // load below is a candidate to replace with
    // cp.async.bulk.tensor.2d.shared::cta.global (mbarrier-tracked)
    // instead of the per-thread cp.async.ca path used here. Not wired
    // yet -- mbarrier init/arrive/wait plumbing is the remaining piece.
    // The cp.async path below is what executes on every architecture
    // (on sm_75 the pipeline primitives fall back to synchronous copies).
    //
    // A negative block id is the host allocator's "unused slot" sentinel
    // (PagedKVCache::export_block_table). Never turn it into an arena
    // offset: size_t(-1) * bytes_per_block is a wild pointer.
    const int32_t first_block_id = cp.block_table.block_id(seq_idx, lb_begin);
    if (first_block_id < 0) {
        finish_empty();
        return;
    }
    const size_t first_block_base = static_cast<size_t>(first_block_id) * cp.bytes_per_block;
    async_load_tile(L.k[0], cp.kv_arena_base + first_block_base + k_plane_off, tile_bytes, tid, kThreadsPerCta);
    async_load_tile(L.v[0], cp.kv_arena_base + first_block_base + v_plane_off, tile_bytes, tid, kThreadsPerCta);
    __pipeline_commit();

    for (int32_t lb = lb_begin; lb < num_logical_blocks; ++lb) {
        const int cur = (lb - lb_begin) & 1;      // double-buffer parity is relative to this CTA's first block
        const int nxt = (lb - lb_begin + 1) & 1;

        __pipeline_wait_prior(0);
        __syncthreads();

        if (lb + 1 < num_logical_blocks) {
            const int32_t next_block_id = cp.block_table.block_id(seq_idx, lb + 1);
            if (next_block_id < 0) {
                // Unallocated slot before the claimed length: attend only
                // over the blocks that really exist (CTA-uniform decision).
                num_logical_blocks = lb + 1;
            } else {
                const size_t next_block_base = static_cast<size_t>(next_block_id) * cp.bytes_per_block;
                async_load_tile(L.k[nxt], cp.kv_arena_base + next_block_base + k_plane_off, tile_bytes, tid, kThreadsPerCta);
                async_load_tile(L.v[nxt], cp.kv_arena_base + next_block_base + v_plane_off, tile_bytes, tid, kThreadsPerCta);
                __pipeline_commit();
            }
        }

        const int32_t tokens_in_this_block = min(cp.block_size, num_valid_kv_tokens - lb * cp.block_size);
        const int32_t num_token_groups = (cp.block_size + kWarpsPerCta - 1) / kWarpsPerCta;
        uint8_t* __restrict__ smem_k = L.k[cur];
        uint8_t* __restrict__ smem_v = L.v[cur];

        for (int32_t tg = 0; tg < num_token_groups; ++tg) {
            const int32_t token_in_block = tg * kWarpsPerCta + warp_id;
            if (token_in_block >= tokens_in_this_block) continue;

            const uint8_t* __restrict__ k_vec = smem_k + static_cast<size_t>(token_in_block) * bytes_per_vec;
            const uint8_t* __restrict__ v_vec = smem_v + static_cast<size_t>(token_in_block) * bytes_per_vec;
            const float* __restrict__ k_meta = reinterpret_cast<const float*>(k_vec + packed_bytes);
            const float* __restrict__ v_meta = reinterpret_cast<const float*>(v_vec + packed_bytes);

            float k_reg[kElemsPerThread];
            float v_reg[kElemsPerThread];
            #pragma unroll
            for (int e = 0; e < kElemsPerThread; ++e) {
                const int elem = lane * kElemsPerThread + e;
                k_reg[e] = dequantize_element(P, k_vec, k_meta, elem, cp.quant_group_size);
                v_reg[e] = dequantize_element(P, v_vec, v_meta, elem, cp.quant_group_size);
            }

            for (int32_t qh = 0; qh < qhpg; ++qh) {
                float q_reg[kElemsPerThread];
                #pragma unroll
                for (int e = 0; e < kElemsPerThread; ++e) {
                    const int elem = lane * kElemsPerThread + e;
                    q_reg[e] = __half2float(L.q[static_cast<size_t>(qh) * cp.head_dim + elem]);
                }
                float partial = 0.0f;
                #pragma unroll
                for (int e = 0; e < kElemsPerThread; ++e) partial += q_reg[e] * k_reg[e];
                const float score = warp_reduce_sum32(partial) * cp.scale;

                const int idx = (warp_id * qhpg + qh) * 32 + lane;
                const float old_max = L.s_max[idx];
                const float old_sum = L.s_sum[idx];
                const float new_max = fmaxf(old_max, score);
                const float c_old = __expf(old_max - new_max);
                const float p = __expf(score - new_max);
                L.s_max[idx] = new_max;
                L.s_sum[idx] = old_sum * c_old + p;
                #pragma unroll
                for (int e = 0; e < kElemsPerThread; ++e) {
                    L.s_acc[idx * kElemsPerThread + e] = L.s_acc[idx * kElemsPerThread + e] * c_old + p * v_reg[e];
                }
            }
        }
        __syncthreads();
    }

    if (warp_id == 0) {
        for (int32_t qh = 0; qh < qhpg; ++qh) {
            float fmax = -FLT_MAX;
            float fsum = 0.0f;
            float facc[kElemsPerThread];
            #pragma unroll
            for (int e = 0; e < kElemsPerThread; ++e) facc[e] = 0.0f;

            #pragma unroll
            for (int w = 0; w < kWarpsPerCta; ++w) {
                const int idx = (w * qhpg + qh) * 32 + lane;
                const float wmax = L.s_max[idx];
                const float wsum = L.s_sum[idx];
                const float new_max = fmaxf(fmax, wmax);
                const float c_old = __expf(fmax - new_max);
                const float c_new = __expf(wmax - new_max);
                fsum = fsum * c_old + wsum * c_new;
                #pragma unroll
                for (int e = 0; e < kElemsPerThread; ++e) {
                    facc[e] = facc[e] * c_old + L.s_acc[idx * kElemsPerThread + e] * c_new;
                }
                fmax = new_max;
            }

            if (is_split) {
                const size_t slot = (static_cast<size_t>(so.row) * cp.num_q_heads + kv_head * qhpg + qh) * so.num_splits + so.split_idx;
                #pragma unroll
                for (int e = 0; e < kElemsPerThread; ++e)
                    so.part_acc[slot * cp.head_dim + lane * kElemsPerThread + e] = facc[e];
                if (lane == 0) { so.part_ml[slot * 2] = fmax; so.part_ml[slot * 2 + 1] = fsum; }
            } else {
                const float inv_sum = (fsum > 0.0f) ? (1.0f / fsum) : 0.0f;
                #pragma unroll
                for (int e = 0; e < kElemsPerThread; ++e) {
                    const int elem = lane * kElemsPerThread + e;
                    out_ptr[static_cast<size_t>(qh) * cp.head_dim + elem] = __float2half(facc[e] * inv_sum);
                }
            }
        }
    }
}

template <KVPrecision P>
__global__ void __launch_bounds__(kThreadsPerCta, 6)
decode_kernel_v2(PagedAttentionDecodeParams params) {
    const int32_t seq_idx = params.seq_indices[blockIdx.x];
    const int32_t kv_head = blockIdx.y;
    const int32_t qhpg = params.common.num_q_heads / params.common.num_kv_heads;
    const int32_t num_tokens = params.common.block_table.num_tokens(seq_idx);

    const __half* __restrict__ q_ptr = params.q
        + static_cast<size_t>(seq_idx) * params.common.num_q_heads * params.common.head_dim
        + static_cast<size_t>(kv_head) * qhpg * params.common.head_dim;
    __half* __restrict__ out_ptr = params.out
        + static_cast<size_t>(seq_idx) * params.common.num_q_heads * params.common.head_dim
        + static_cast<size_t>(kv_head) * qhpg * params.common.head_dim;

    extern __shared__ uint8_t smem[];
    attention_core<P>(q_ptr, out_ptr, seq_idx, kv_head, qhpg, num_tokens, params.common, smem,
                      SplitOut{nullptr, nullptr, 0, 1, 0});
}

// Split-K decode: grid = (rows, kv_heads, num_splits). Each CTA attends over one
// contiguous slice of the sequence's blocks and writes an unnormalised partial.
template <KVPrecision P>
__global__ void __launch_bounds__(kThreadsPerCta, 6)
decode_kernel_split(PagedAttentionDecodeParams params, float* __restrict__ part_acc, float* __restrict__ part_ml) {
    const int32_t seq_idx = params.seq_indices[blockIdx.x];
    const int32_t kv_head = blockIdx.y;
    const int32_t qhpg = params.common.num_q_heads / params.common.num_kv_heads;
    const int32_t num_tokens = params.common.block_table.num_tokens(seq_idx);

    const __half* __restrict__ q_ptr = params.q
        + static_cast<size_t>(seq_idx) * params.common.num_q_heads * params.common.head_dim
        + static_cast<size_t>(kv_head) * qhpg * params.common.head_dim;

    extern __shared__ uint8_t smem[];
    attention_core<P>(q_ptr, /*out_ptr=*/nullptr, seq_idx, kv_head, qhpg, num_tokens, params.common, smem,
                      SplitOut{part_acc, part_ml, static_cast<int32_t>(blockIdx.z), static_cast<int32_t>(gridDim.z),
                               static_cast<int32_t>(blockIdx.x)});
}

// Combines the per-split partials of one (row, q_head) into the final fp16 output:
//   M = max_s m_s;  L = sum_s l_s * exp(m_s - M);  out = (sum_s acc_s * exp(m_s - M)) / L
// grid = (rows, num_q_heads); threads stride over head_dim.
__global__ void __launch_bounds__(kThreadsPerCta)
decode_split_reduce_kernel(const float* __restrict__ part_acc, const float* __restrict__ part_ml,
                           __half* __restrict__ out, const int32_t* __restrict__ seq_indices,
                           int32_t num_q_heads, int32_t head_dim, int32_t num_splits) {
    const int32_t row = blockIdx.x;
    const int32_t qh = blockIdx.y;
    const int32_t seq_idx = seq_indices[row];
    const size_t slot0 = (static_cast<size_t>(row) * num_q_heads + qh) * num_splits;

    float M = -FLT_MAX;
    for (int32_t sp = 0; sp < num_splits; ++sp) M = fmaxf(M, part_ml[(slot0 + sp) * 2]);
    float L = 0.0f;
    for (int32_t sp = 0; sp < num_splits; ++sp) L += part_ml[(slot0 + sp) * 2 + 1] * __expf(part_ml[(slot0 + sp) * 2] - M);

    for (int32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int32_t sp = 0; sp < num_splits; ++sp)
            acc += part_acc[(slot0 + sp) * head_dim + d] * __expf(part_ml[(slot0 + sp) * 2] - M);
        out[(static_cast<size_t>(seq_idx) * num_q_heads + qh) * head_dim + d] = __float2half(L > 0.0f ? acc / L : 0.0f);
    }
}

template <KVPrecision P>
__global__ void __launch_bounds__(kThreadsPerCta, 6)
prefill_chunk_kernel_v2(PagedAttentionPrefillChunkParams params) {
    const int32_t q_idx = blockIdx.x;
    const int32_t kv_head = blockIdx.y;
    const int32_t seq_idx = params.seq_indices[q_idx];
    const int32_t causal_len = params.query_abs_pos[q_idx] + 1;
    const int32_t qhpg = params.common.num_q_heads / params.common.num_kv_heads;

    const __half* __restrict__ q_ptr = params.q
        + static_cast<size_t>(q_idx) * params.common.num_q_heads * params.common.head_dim
        + static_cast<size_t>(kv_head) * qhpg * params.common.head_dim;
    __half* __restrict__ out_ptr = params.out
        + static_cast<size_t>(q_idx) * params.common.num_q_heads * params.common.head_dim
        + static_cast<size_t>(kv_head) * qhpg * params.common.head_dim;

    extern __shared__ uint8_t smem[];
    attention_core<P>(q_ptr, out_ptr, seq_idx, kv_head, qhpg, causal_len, params.common, smem,
                      SplitOut{nullptr, nullptr, 0, 1, 0});
}

// Host-side validation of the layout fields the kernels trust blindly.
// Everything the device code uses to compute arena offsets is checked
// here once, so a mis-filled params struct fails with
// cudaErrorInvalidValue instead of becoming an out-of-bounds GPU read.
bool validate_common_params(const PagedAttentionCommonParams& c, int32_t qhpg) {
    if (c.kv_arena_base == nullptr) return false;
    if (c.block_table.block_ids == nullptr || c.block_table.seq_num_tokens == nullptr) return false;
    if (c.block_table.max_logical_blocks_per_seq <= 0) return false;
    if (c.block_size <= 0 || c.block_size > 4096) return false;
    if (c.num_layers <= 0 || c.layer < 0 || c.layer >= c.num_layers) return false;
    if (!(c.scale > 0.0f) || !std::isfinite(c.scale)) return false;
    if (c.precision != KVPrecision::FP16 && c.precision != KVPrecision::INT4 && c.precision != KVPrecision::INT2) return false;
    const size_t bpv = bytes_per_token_vector(c.precision, c.head_dim, c.quant_group_size);
    const size_t expected_stride = static_cast<size_t>(c.block_size) * bpv;
    if (c.layer_head_stride != expected_stride) return false;  // kv_slice_offset() would mis-address every plane
    const size_t planes = static_cast<size_t>(c.num_layers) * static_cast<size_t>(c.num_kv_heads) * 2;
    if (c.bytes_per_block < planes * expected_stride) return false;  // planes would overrun the block
    if (c.bytes_per_block % 16 != 0) return false;                   // 16B cp.async alignment of every tile
    // The kernel's shared-memory partition must fit this device's opt-in limit.
    const size_t smem = compute_shared_mem_bytes(static_cast<int32_t>(c.precision), c.head_dim,
                                                 c.quant_group_size, c.block_size, qhpg);
    int dev = 0, max_optin = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) return false;
    return smem <= static_cast<size_t>(max_optin);
}

template <KVPrecision P>
cudaError_t launch_decode_impl(const PagedAttentionDecodeParams& params, size_t smem_bytes, cudaStream_t stream) {
    auto* kernel = decode_kernel_v2<P>;
    if (smem_bytes > 48 * 1024) {
        cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
        if (e != cudaSuccess) return e;
    }
    dim3 grid(params.num_active_seqs, params.common.num_kv_heads);
    dim3 block(kThreadsPerCta);
    kernel<<<grid, block, smem_bytes, stream>>>(params);
    return cudaGetLastError();
}

template <KVPrecision P>
cudaError_t launch_decode_split_impl(const PagedAttentionDecodeParams& params, size_t smem_bytes,
                                     int32_t num_splits, cudaStream_t stream) {
    auto* kernel = decode_kernel_split<P>;
    if (smem_bytes > 48 * 1024) {
        cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
        if (e != cudaSuccess) return e;
    }
    const size_t rows = static_cast<size_t>(params.num_active_seqs);
    float* part_acc = params.split_workspace;
    float* part_ml = part_acc + rows * params.common.num_q_heads * static_cast<size_t>(num_splits) * params.common.head_dim;
    dim3 grid(params.num_active_seqs, params.common.num_kv_heads, num_splits);
    kernel<<<grid, dim3(kThreadsPerCta), smem_bytes, stream>>>(params, part_acc, part_ml);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    dim3 rgrid(params.num_active_seqs, params.common.num_q_heads);
    decode_split_reduce_kernel<<<rgrid, dim3(kThreadsPerCta), 0, stream>>>(
        part_acc, part_ml, params.out, params.seq_indices,
        params.common.num_q_heads, params.common.head_dim, num_splits);
    return cudaGetLastError();
}

template <KVPrecision P>
cudaError_t launch_prefill_impl(const PagedAttentionPrefillChunkParams& params, size_t smem_bytes, cudaStream_t stream) {
    auto* kernel = prefill_chunk_kernel_v2<P>;
    if (smem_bytes > 48 * 1024) {
        cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
        if (e != cudaSuccess) return e;
    }
    dim3 grid(params.num_active_queries, params.common.num_kv_heads);
    dim3 block(kThreadsPerCta);
    kernel<<<grid, block, smem_bytes, stream>>>(params);
    return cudaGetLastError();
}

} // namespace

size_t paged_attention_decode_workspace_bytes(int32_t num_active_seqs, int32_t num_q_heads,
                                              int32_t head_dim, int32_t max_splits) {
    if (num_active_seqs <= 0 || num_q_heads <= 0 || head_dim <= 0 || max_splits <= 0) return 0;
    return static_cast<size_t>(num_active_seqs) * num_q_heads * static_cast<size_t>(max_splits) *
           (static_cast<size_t>(head_dim) + 2) * sizeof(float);
}

int32_t paged_attention_decode_effective_splits(const PagedAttentionDecodeParams& p) {
    if (p.num_active_seqs <= 0 || p.common.num_kv_heads <= 0 || p.common.num_q_heads <= 0 ||
        p.common.head_dim <= 0 || p.num_splits < 0)
        return 0;
    if (p.split_workspace == nullptr || p.num_splits == 1) return 1;
    if (reinterpret_cast<uintptr_t>(p.split_workspace) % sizeof(float) != 0) return 0;

    const size_t per_split = paged_attention_decode_workspace_bytes(p.num_active_seqs, p.common.num_q_heads,
                                                                    p.common.head_dim, 1);
    const int64_t fit = static_cast<int64_t>(p.split_workspace_bytes / per_split);
    int64_t cap = std::min<int64_t>(fit, kMaxDecodeSplits);
    cap = std::min<int64_t>(cap, p.common.block_table.max_logical_blocks_per_seq);  // more splits than blocks is pointless
    if (cap < 2) return 1;

    int64_t want;
    if (p.num_splits > 1) {
        want = p.num_splits;
    } else {  // auto: aim for ~4 CTAs per SM, but never fewer than 4 blocks per split
        int dev = 0, sms = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0)
            return 1;
        const int64_t base_ctas = static_cast<int64_t>(p.num_active_seqs) * p.common.num_kv_heads;
        const int64_t target = static_cast<int64_t>(sms) * 4;
        want = (target + base_ctas - 1) / base_ctas;
        want = std::min<int64_t>(want, p.common.block_table.max_logical_blocks_per_seq / 4);
    }
    return static_cast<int32_t>(std::max<int64_t>(1, std::min(want, cap)));
}

cudaError_t launch_paged_attention_decode(const PagedAttentionDecodeParams& params, cudaStream_t stream) {
    if (params.common.head_dim != kHeadDim) return cudaErrorInvalidValue;
    if (params.num_active_seqs <= 0) return cudaErrorInvalidValue;
    if (params.common.num_kv_heads <= 0 || params.common.num_q_heads <= 0) return cudaErrorInvalidValue;
    if (params.common.num_q_heads % params.common.num_kv_heads != 0) return cudaErrorInvalidValue;
    const int32_t qhpg = params.common.num_q_heads / params.common.num_kv_heads;
    if (qhpg > kMaxQueryHeadsPerKVHead) return cudaErrorInvalidValue;
    const char* err = nullptr;
    if (!validate_quant_layout(params.common.precision, params.common.head_dim, params.common.quant_group_size, &err))
        return cudaErrorInvalidValue;
    if (params.q == nullptr || params.out == nullptr || params.seq_indices == nullptr) return cudaErrorInvalidValue;
    if (!validate_common_params(params.common, qhpg)) return cudaErrorInvalidValue;

    const size_t smem_bytes = compute_shared_mem_bytes(
        static_cast<int32_t>(params.common.precision), params.common.head_dim,
        params.common.quant_group_size, params.common.block_size, qhpg);

    const int32_t splits = paged_attention_decode_effective_splits(params);
    if (splits == 0) return cudaErrorInvalidValue;
    if (splits > 1) {
        switch (params.common.precision) {
            case KVPrecision::FP16: return launch_decode_split_impl<KVPrecision::FP16>(params, smem_bytes, splits, stream);
            case KVPrecision::INT4: return launch_decode_split_impl<KVPrecision::INT4>(params, smem_bytes, splits, stream);
            case KVPrecision::INT2: return launch_decode_split_impl<KVPrecision::INT2>(params, smem_bytes, splits, stream);
        }
        return cudaErrorInvalidValue;
    }

    switch (params.common.precision) {
        case KVPrecision::FP16: return launch_decode_impl<KVPrecision::FP16>(params, smem_bytes, stream);
        case KVPrecision::INT4: return launch_decode_impl<KVPrecision::INT4>(params, smem_bytes, stream);
        case KVPrecision::INT2: return launch_decode_impl<KVPrecision::INT2>(params, smem_bytes, stream);
    }
    return cudaErrorInvalidValue;
}

cudaError_t launch_paged_attention_prefill_chunk(const PagedAttentionPrefillChunkParams& params, cudaStream_t stream) {
    if (params.common.head_dim != kHeadDim) return cudaErrorInvalidValue;
    if (params.num_active_queries <= 0) return cudaErrorInvalidValue;
    if (params.query_abs_pos == nullptr) return cudaErrorInvalidValue;
    if (params.common.num_kv_heads <= 0 || params.common.num_q_heads <= 0) return cudaErrorInvalidValue;
    if (params.common.num_q_heads % params.common.num_kv_heads != 0) return cudaErrorInvalidValue;
    const int32_t qhpg = params.common.num_q_heads / params.common.num_kv_heads;
    if (qhpg > kMaxQueryHeadsPerKVHead) return cudaErrorInvalidValue;
    const char* err = nullptr;
    if (!validate_quant_layout(params.common.precision, params.common.head_dim, params.common.quant_group_size, &err))
        return cudaErrorInvalidValue;
    if (params.q == nullptr || params.out == nullptr || params.seq_indices == nullptr) return cudaErrorInvalidValue;
    if (!validate_common_params(params.common, qhpg)) return cudaErrorInvalidValue;

    const size_t smem_bytes = compute_shared_mem_bytes(
        static_cast<int32_t>(params.common.precision), params.common.head_dim,
        params.common.quant_group_size, params.common.block_size, qhpg);

    switch (params.common.precision) {
        case KVPrecision::FP16: return launch_prefill_impl<KVPrecision::FP16>(params, smem_bytes, stream);
        case KVPrecision::INT4: return launch_prefill_impl<KVPrecision::INT4>(params, smem_bytes, stream);
        case KVPrecision::INT2: return launch_prefill_impl<KVPrecision::INT2>(params, smem_bytes, stream);
    }
    return cudaErrorInvalidValue;
}

cudaError_t create_kv_arena_tensor_map(
        const void* kv_arena_base,
        int64_t num_phys_blocks,
        int64_t bytes_per_block,
        int64_t box_bytes,
        CUtensorMap* out_map) {
    if (kv_arena_base == nullptr || out_map == nullptr) return cudaErrorInvalidValue;
    if (num_phys_blocks <= 0 || bytes_per_block <= 0) return cudaErrorInvalidValue;
    // cuTensorMapEncodeTiled: every boxDim[i] must be <= 256 elements
    // (the element type here is uint8, so box_bytes <= 256). The header
    // comment previously claimed a larger limit; larger values would make
    // the encode call fail, so reject them up front with a clear contract.
    constexpr int64_t kMaxTmaBoxDim = 256;
    if (box_bytes <= 0 || (box_bytes % 16) != 0 || box_bytes > bytes_per_block || box_bytes > kMaxTmaBoxDim)
        return cudaErrorInvalidValue;

    int device = 0;
    cudaError_t e = cudaGetDevice(&device);
    if (e != cudaSuccess) return e;
    cudaDeviceProp prop{};
    e = cudaGetDeviceProperties(&prop, device);
    if (e != cudaSuccess) return e;
    if (prop.major < 9) return cudaErrorNotSupported; // TMA is sm_90+ only

    // Tensor viewed as [num_phys_blocks, bytes_per_block], row-major,
    // element type uint8. Box = [1, box_bytes]: one physical block's
    // worth of bytes (or a sub-slice of it) per TMA load, with the
    // physical-block coordinate supplied dynamically at the PTX call
    // site (this is what makes it usable for the block-table-indirected
    // paged layout -- the descriptor's base tensor is the whole arena,
    // and each load picks its row via block_id at kernel runtime).
    uint64_t globalDim[2] = {
        static_cast<uint64_t>(bytes_per_block),
        static_cast<uint64_t>(num_phys_blocks),
    };
    uint64_t globalStrides[1] = {
        static_cast<uint64_t>(bytes_per_block), // stride between rows, in elements (uint8 => bytes)
    };
    uint32_t boxDim[2] = {
        static_cast<uint32_t>(box_bytes),
        1u,
    };
    uint32_t elementStrides[2] = {1u, 1u};

    CUresult r = cuTensorMapEncodeTiled(
        out_map,
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        /*tensorRank=*/2,
        const_cast<void*>(kv_arena_base),
        globalDim,
        globalStrides,
        boxDim,
        elementStrides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

    if (r != CUDA_SUCCESS) return cudaErrorInvalidValue;
    return cudaSuccess;
}

} // namespace hexcore::cuda
