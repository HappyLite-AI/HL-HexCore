// tools/mock_cuda/mock_cuda.cpp
//
// A CPU-only stand-in for the CUDA runtime and for the attention/quantization LIBRARY entry points,
// used ONLY to test the test harnesses themselves (tests/cuda/test_attention_fuzz.cu) on a machine
// without a GPU: it checks that the harness builds arenas/tables correctly, indexes rows correctly,
// compares sensibly, is reproducible and deterministic, and -- with HEXCORE_MOCK_BUG=<n> -- that it
// really FAILS when the "kernel" is wrong. It proves nothing about the real CUDA kernels.
//
//   g++ -std=c++17 -O2 -x c++ -I<cuda include dir> -Iinclude tests/cuda/test_attention_fuzz.cu
//       tools/mock_cuda/mock_cuda.cpp -o fuzz_mock
//
// HEXCORE_MOCK_BUG: 1 = attends over len-1 tokens   2 = reads the wrong layer
//                   3 = ignores seq_indices order   4 = non-deterministic output
//                   5 = scribbles on an inactive row 6 = quantiser divides by a zero range
//                   7 = split request silently ignored (effective splits always 1)
//                   8 = prefill off by one position  9 = reads one token past the end (stale/poison data)
//                  10 = the ORIGINAL T4 quantiser bug: odd elements get their even neighbour's code
//                  11 = quantiser ORs into the destination (depends on stale output memory)
#include "hexcore/cuda/paged_attention_kernel.cuh"
#include "hexcore/cuda/quant_layout.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
int mock_bug() {
    static const int b = [] { const char* e = std::getenv("HEXCORE_MOCK_BUG"); return e ? std::atoi(e) : 0; }();
    return b;
}
cudaError_t g_last = cudaSuccess;
unsigned long long g_noise_counter = 0;
}  // namespace

// ------------------------------------------------------------------ CUDA runtime stand-ins
extern "C" {
cudaError_t cudaMalloc(void** p, size_t n) {
    *p = std::malloc(n ? n : 1);
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
cudaError_t cudaMemcpy(void* dst, const void* src, size_t n, enum cudaMemcpyKind) { std::memcpy(dst, src, n); return cudaSuccess; }
cudaError_t cudaMemset(void* p, int v, size_t n) { std::memset(p, v, n); return cudaSuccess; }
cudaError_t cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t) { std::memset(p, v, n); return cudaSuccess; }
cudaError_t cudaDeviceSynchronize(void) { return cudaSuccess; }
cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int) { *s = reinterpret_cast<cudaStream_t>(0x1); return cudaSuccess; }
cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
cudaError_t cudaDeviceGetAttribute(int* v, enum cudaDeviceAttr a, int) {
    if (a == cudaDevAttrMaxSharedMemoryPerBlockOptin) *v = 65536;
    else if (a == cudaDevAttrMultiProcessorCount) *v = 40;
    else *v = 0;
    return cudaSuccess;
}
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
cudaError_t cudaGetDeviceProperties(struct cudaDeviceProp* p, int) {
#else
cudaError_t cudaGetDeviceProperties_v2(struct cudaDeviceProp* p, int) {
#endif
    std::memset(p, 0, sizeof(*p));
    std::strcpy(p->name, "MOCK CPU (no GPU)");
    p->major = 7; p->minor = 5; p->multiProcessorCount = 40;
    return cudaSuccess;
}
const char* cudaGetErrorString(cudaError_t e) {
    switch (e) {
        case cudaSuccess: return "no error";
        case cudaErrorInvalidValue: return "invalid argument";
        case cudaErrorMemoryAllocation: return "out of memory";
        default: return "mock error";
    }
}
cudaError_t cudaGetLastError(void) { const cudaError_t e = g_last; g_last = cudaSuccess; return e; }
}

namespace hexcore::cuda {

namespace {

float half_at(const void* p, int i) { __half h; std::memcpy(&h, static_cast<const uint8_t*>(p) + 2 * i, 2); return __half2float(h); }

void unpack(KVPrecision prec, int group, const uint8_t* vec, float* out) {
    const size_t packed = packed_bytes_per_vector(prec, kHeadDim);
    if (prec == KVPrecision::FP16) { for (int i = 0; i < kHeadDim; ++i) out[i] = half_at(vec, i); return; }
    const float* meta = reinterpret_cast<const float*>(vec + packed);
    for (int i = 0; i < kHeadDim; ++i) {
        uint8_t code;
        if (prec == KVPrecision::INT4) { const uint8_t b = vec[i >> 1]; code = (i & 1) ? (b >> 4) : (b & 0x0F); }
        else { const uint8_t b = vec[i >> 2]; code = (b >> ((i & 3) * 2)) & 0x03; }
        const int g = i / group;
        out[i] = static_cast<float>(code) * meta[2 * g] + meta[2 * g + 1];
    }
}

bool validate(const PagedAttentionCommonParams& c, int qhpg) {
    if (c.head_dim != kHeadDim) return false;
    if (c.num_kv_heads <= 0 || c.num_q_heads <= 0 || c.num_q_heads % c.num_kv_heads != 0) return false;
    if (qhpg > kMaxQueryHeadsPerKVHead) return false;
    const char* err = nullptr;
    if (!validate_quant_layout(c.precision, c.head_dim, c.quant_group_size, &err)) return false;
    if (c.kv_arena_base == nullptr || c.block_table.block_ids == nullptr || c.block_table.seq_num_tokens == nullptr) return false;
    if (c.block_table.max_logical_blocks_per_seq <= 0) return false;
    if (c.block_size <= 0 || c.block_size > 4096) return false;
    if (c.num_layers <= 0 || c.layer < 0 || c.layer >= c.num_layers) return false;
    if (!(c.scale > 0.0f) || !std::isfinite(c.scale)) return false;
    if (c.precision != KVPrecision::FP16 && c.precision != KVPrecision::INT4 && c.precision != KVPrecision::INT2) return false;
    const size_t bpv = bytes_per_token_vector(c.precision, c.head_dim, c.quant_group_size);
    const size_t stride = static_cast<size_t>(c.block_size) * bpv;
    if (c.layer_head_stride != stride) return false;
    const size_t planes = static_cast<size_t>(c.num_layers) * c.num_kv_heads * 2;
    if (c.bytes_per_block < planes * stride || c.bytes_per_block % 16 != 0) return false;
    return true;
}

// softmax(q.K/sqrt(d)) V over the first `len` tokens of one (slot, kv_head); reads the arena through
// the library's own kv_slice_offset(), exactly like the kernel does.
void attend(const PagedAttentionCommonParams& c, int slot, int kv_head, const __half* q, int len, __half* out) {
    const int width = c.block_table.max_logical_blocks_per_seq;
    len = std::min<int64_t>(len, static_cast<int64_t>(width) * c.block_size);
    if (mock_bug() == 1 && len > 1) --len;
    const size_t bpv = bytes_per_token_vector(c.precision, c.head_dim, c.quant_group_size);
    const int layer = (mock_bug() == 2) ? (c.layer + 1) % c.num_layers : c.layer;
    if (mock_bug() == 9) ++len;  // one token past the end (clamped by the table width below)
    len = std::min<int64_t>(len, static_cast<int64_t>(width) * c.block_size);
    std::vector<double> sc;
    std::vector<float> K(static_cast<size_t>(len) * kHeadDim), V(static_cast<size_t>(len) * kHeadDim);
    int usable = 0;
    for (int t = 0; t < len; ++t) {
        const int32_t pb = c.block_table.block_ids[static_cast<size_t>(slot) * width + t / c.block_size];
        if (pb < 0) break;                                   // unallocated block: attend only to what exists
        const int tib = t % c.block_size;
        const uint8_t* base = c.kv_arena_base + static_cast<size_t>(pb) * c.bytes_per_block;
        unpack(c.precision, c.quant_group_size, base + kv_slice_offset(layer, kv_head, false, tib, c.num_kv_heads, c.layer_head_stride, bpv), &K[static_cast<size_t>(t) * kHeadDim]);
        unpack(c.precision, c.quant_group_size, base + kv_slice_offset(layer, kv_head, true, tib, c.num_kv_heads, c.layer_head_stride, bpv), &V[static_cast<size_t>(t) * kHeadDim]);
        ++usable;
    }
    float res[kHeadDim];
    if (usable == 0) {
        for (int i = 0; i < kHeadDim; ++i) res[i] = 0.f;
    } else {
        sc.resize(usable);
        double mx = -1e300;
        for (int t = 0; t < usable; ++t) {
            double d = 0;
            for (int i = 0; i < kHeadDim; ++i) d += static_cast<double>(__half2float(q[i])) * K[static_cast<size_t>(t) * kHeadDim + i];
            sc[t] = d * c.scale;
            mx = std::max(mx, sc[t]);
        }
        double sum = 0;
        for (int t = 0; t < usable; ++t) { sc[t] = std::exp(sc[t] - mx); sum += sc[t]; }
        for (int i = 0; i < kHeadDim; ++i) {
            double a = 0;
            for (int t = 0; t < usable; ++t) a += sc[t] * V[static_cast<size_t>(t) * kHeadDim + i];
            res[i] = static_cast<float>(a / sum);
        }
    }
    if (mock_bug() == 4) { ++g_noise_counter; res[0] += static_cast<float>(g_noise_counter % 7) * 0.01f; }   // different every launch
    for (int i = 0; i < kHeadDim; ++i) out[i] = __float2half(res[i]);
}

}  // namespace

size_t paged_attention_decode_workspace_bytes(int32_t num_active_seqs, int32_t num_q_heads, int32_t head_dim, int32_t max_splits) {
    if (num_active_seqs <= 0 || num_q_heads <= 0 || head_dim <= 0 || max_splits <= 0) return 0;
    return static_cast<size_t>(num_active_seqs) * num_q_heads * static_cast<size_t>(max_splits) *
           (static_cast<size_t>(head_dim) + 2) * sizeof(float);
}

int32_t paged_attention_decode_effective_splits(const PagedAttentionDecodeParams& p) {
    if (p.num_active_seqs <= 0 || p.common.num_kv_heads <= 0 || p.common.num_q_heads <= 0 || p.common.head_dim <= 0 || p.num_splits < 0) return 0;
    if (p.split_workspace == nullptr || p.num_splits == 1) return 1;
    if (mock_bug() == 7) return 1;
    const size_t per_split = paged_attention_decode_workspace_bytes(p.num_active_seqs, p.common.num_q_heads, p.common.head_dim, 1);
    const int64_t fit = static_cast<int64_t>(p.split_workspace_bytes / per_split);
    int64_t cap = std::min<int64_t>(fit, kMaxDecodeSplits);
    cap = std::min<int64_t>(cap, p.common.block_table.max_logical_blocks_per_seq);
    if (cap < 2) return 1;
    int64_t want;
    if (p.num_splits > 1) want = p.num_splits;
    else {
        const int64_t base_ctas = static_cast<int64_t>(p.num_active_seqs) * p.common.num_kv_heads;
        want = (40 * 4 + base_ctas - 1) / base_ctas;
        want = std::min<int64_t>(want, p.common.block_table.max_logical_blocks_per_seq / 4);
    }
    return static_cast<int32_t>(std::max<int64_t>(1, std::min(want, cap)));
}

cudaError_t launch_paged_attention_decode(const PagedAttentionDecodeParams& p, cudaStream_t) {
    if (p.num_active_seqs <= 0 || p.common.num_kv_heads <= 0 || p.common.num_q_heads <= 0) return cudaErrorInvalidValue;
    if (p.common.num_q_heads % p.common.num_kv_heads != 0) return cudaErrorInvalidValue;
    const int qhpg = p.common.num_q_heads / p.common.num_kv_heads;
    if (!validate(p.common, qhpg)) return cudaErrorInvalidValue;
    if (p.q == nullptr || p.out == nullptr || p.seq_indices == nullptr) return cudaErrorInvalidValue;
    if (paged_attention_decode_effective_splits(p) == 0) return cudaErrorInvalidValue;
    const int nq = p.common.num_q_heads;
    for (int i = 0; i < p.num_active_seqs; ++i) {
        const int slot = (mock_bug() == 3) ? i : p.seq_indices[i];
        const int len = p.common.block_table.seq_num_tokens[slot];
        for (int qh = 0; qh < nq; ++qh)
            attend(p.common, slot, qh / qhpg, p.q + (static_cast<size_t>(slot) * nq + qh) * kHeadDim, len,
                   p.out + (static_cast<size_t>(slot) * nq + qh) * kHeadDim);
    }
    if (mock_bug() == 5) {   // scribble on slot 0's row even if it is inactive
        for (int i = 0; i < kHeadDim; ++i) p.out[i] = __float2half(0.f);
    }
    return cudaSuccess;
}

cudaError_t launch_paged_attention_prefill_chunk(const PagedAttentionPrefillChunkParams& p, cudaStream_t) {
    if (p.num_active_queries <= 0 || p.common.num_kv_heads <= 0 || p.common.num_q_heads <= 0) return cudaErrorInvalidValue;
    if (p.common.num_q_heads % p.common.num_kv_heads != 0) return cudaErrorInvalidValue;
    const int qhpg = p.common.num_q_heads / p.common.num_kv_heads;
    if (!validate(p.common, qhpg)) return cudaErrorInvalidValue;
    if (p.q == nullptr || p.out == nullptr || p.seq_indices == nullptr || p.query_abs_pos == nullptr) return cudaErrorInvalidValue;
    const int nq = p.common.num_q_heads;
    for (int i = 0; i < p.num_active_queries; ++i) {
        const int slot = p.seq_indices[i];
        const int causal = p.query_abs_pos[i] + 1 + ((mock_bug() == 8) ? 1 : 0);
        for (int qh = 0; qh < nq; ++qh)
            attend(p.common, slot, qh / qhpg, p.q + (static_cast<size_t>(i) * nq + qh) * kHeadDim, causal,
                   p.out + (static_cast<size_t>(i) * nq + qh) * kHeadDim);
    }
    return cudaSuccess;
}

cudaError_t launch_quantize_kv(const __half* src, uint8_t* dst, size_t stride, int n, int head_dim, int group,
                               KVPrecision prec, cudaStream_t) {
    const char* err = nullptr;   // like the real launcher, any head_dim that validate_quant_layout accepts
    if (!validate_quant_layout(prec, head_dim, group, &err)) return cudaErrorInvalidValue;
    const size_t packed = packed_bytes_per_vector(prec, head_dim);
    const int levels = (prec == KVPrecision::INT4) ? 16 : 4;
    for (int v = 0; v < n; ++v) {
        uint8_t* out = dst + static_cast<size_t>(v) * stride;
        if (prec == KVPrecision::FP16) { std::memcpy(out, src + static_cast<size_t>(v) * head_dim, head_dim * 2); continue; }
        if (mock_bug() != 11) std::memset(out, 0, bytes_per_token_vector(prec, head_dim, group));  // bug 11: keep stale bytes
        float* meta = reinterpret_cast<float*>(out + packed);
        for (int g0 = 0; g0 < head_dim; g0 += group) {
            float lo = 1e30f, hi = -1e30f;
            for (int i = 0; i < group; ++i) { const float x = __half2float(src[static_cast<size_t>(v) * head_dim + g0 + i]); lo = std::min(lo, x); hi = std::max(hi, x); }
            float scale = (hi - lo) / static_cast<float>(levels - 1);
            const int g = g0 / group;
            if (mock_bug() == 6 && hi == lo) scale = std::nanf("");   // a zero-range group poisons the scale
            meta[2 * g] = scale; meta[2 * g + 1] = lo;
            for (int i = 0; i < group; ++i) {
                const float x = __half2float(src[static_cast<size_t>(v) * head_dim + g0 + i]);
                float qv = (scale > 0.f) ? (x - lo) / scale : 0.f;
                int code = static_cast<int>(std::lround(qv));
                code = std::max(0, std::min(levels - 1, code));
                const int e = g0 + i;
                if (mock_bug() == 10) {              // reproduce the old kernel: the partner read returned the caller's own code
                    if (prec == KVPrecision::INT4) { if ((e & 1) == 0) out[e >> 1] = static_cast<uint8_t>(code | (code << 4)); }
                    else { if ((e & 3) == 0) out[e >> 2] = static_cast<uint8_t>(code * 0x55); }
                    continue;
                }
                if (prec == KVPrecision::INT4) out[e >> 1] |= static_cast<uint8_t>(code << ((e & 1) * 4));
                else out[e >> 2] |= static_cast<uint8_t>(code << ((e & 3) * 2));
            }
        }
    }
    return cudaSuccess;
}

cudaError_t launch_dequantize_kv(const uint8_t* src, size_t src_stride, __half* dst, int n, int head_dim, int group,
                                 KVPrecision prec, cudaStream_t) {
    const char* err = nullptr;
    if (!validate_quant_layout(prec, head_dim, group, &err) || n <= 0) return cudaErrorInvalidValue;
    const size_t packed = packed_bytes_per_vector(prec, head_dim);
    for (int v = 0; v < n; ++v) {
        const uint8_t* vec = src + static_cast<size_t>(v) * src_stride;
        if (prec == KVPrecision::FP16) { std::memcpy(dst + static_cast<size_t>(v) * head_dim, vec, head_dim * 2); continue; }
        const float* meta = reinterpret_cast<const float*>(vec + packed);
        for (int i = 0; i < head_dim; ++i) {
            uint8_t code;
            if (prec == KVPrecision::INT4) { const uint8_t b = vec[i >> 1]; code = (i & 1) ? (b >> 4) : (b & 0x0F); }
            else { const uint8_t b = vec[i >> 2]; code = (b >> ((i & 3) * 2)) & 0x03; }
            const int g = i / group;
            dst[static_cast<size_t>(v) * head_dim + i] = __float2half(static_cast<float>(code) * meta[2 * g] + meta[2 * g + 1]);
        }
    }
    return cudaSuccess;
}

}  // namespace hexcore::cuda
