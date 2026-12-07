// hexcore/cuda/quant_layout.cu
//
// Implementation of the batch quantize/dequantize kernels declared in
// quant_layout.cuh. See that header for the byte-layout contract this
// code produces/consumes.

#include "hexcore/cuda/quant_layout.cuh"
#include <cfloat>

namespace hexcore::cuda {

namespace {

// One CUDA block == one VECTOR (all head_dim elements), kQuantThreads = 4 full warps, looping over
// head_dim in chunks of kQuantThreads elements.
//
// WHY THIS SHAPE (bug history): the first version used one block per (vector, group) with
// blockDim == group_size and packed the codes with __shfl_sync(0xFFFFFFFF, ...) calls placed inside
// `if ((lane & 1) == 0)`. That is undefined behaviour twice over -- a full-warp mask in a divergent
// branch, and a full-warp mask in a block smaller than a warp -- and on a real T4 every odd element
// (INT4) / three of four elements (INT2) came out with the WRONG code (it reproduced a neighbour's
// code); for group sizes smaller than the codes-per-byte, several blocks also raced on the same byte.
// The kernel/CPU attention tests missed it because they compare the kernel with the CPU decode of the
// SAME packed bytes; only a round-trip against the original input (tests/cuda/test_quantize_roundtrip.cu
// and the fuzz harness) exposes it.
//
// Rules this version follows, so it stays correct:
//   * every __shfl_*_sync is executed by ALL 32 lanes of a full warp (mask 0xFFFFFFFF is then exact),
//     never inside a data-dependent branch; lanes past head_dim take part with dummy values;
//   * chunks start at multiples of kQuantThreads, so a group (power of two <= 32) never straddles a
//     warp and lane parity == element parity;
//   * each output byte is written by exactly ONE thread (no inter-thread/inter-block races).
//
// EXTENSION POINT: group_size > 32 needs a two-level reduction (shuffle + shared memory).
constexpr int kQuantThreads = 128;

template <bool IS_INT4>
__global__ void __launch_bounds__(kQuantThreads) quantize_kv_kernel_impl(
        const __half* __restrict__ src,
        uint8_t* __restrict__ dst,
        size_t dst_stride_bytes,
        int head_dim,
        int group_size) {
    constexpr unsigned kFull = 0xFFFFFFFFu;
    constexpr int kBits = IS_INT4 ? 4 : 2;
    constexpr int kMaxCode = (1 << kBits) - 1;

    const int vector_idx = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;

    const __half* vec_src = src + static_cast<size_t>(vector_idx) * head_dim;
    uint8_t* vec_dst = dst + static_cast<size_t>(vector_idx) * dst_stride_bytes;
    const size_t packed_bytes = packed_bytes_per_vector(IS_INT4 ? KVPrecision::INT4 : KVPrecision::INT2, head_dim);
    float* meta = reinterpret_cast<float*>(vec_dst + packed_bytes);

    // Uniform loop: every thread runs the same number of iterations, so all shuffles below are converged.
    for (int base = 0; base < head_dim; base += kQuantThreads) {
        const int elem = base + tid;
        const bool active = elem < head_dim;
        const float x = active ? __half2float(vec_src[elem]) : 0.0f;

        // Segmented butterfly min/max over exactly `group_size` lanes (power of two <= 32, so a group
        // never crosses a warp boundary); every lane ends with its own group's true min/max.
        float local_min = x;
        float local_max = x;
        for (int offset = group_size / 2; offset > 0; offset >>= 1) {
            local_min = fminf(local_min, __shfl_xor_sync(kFull, local_min, offset, group_size));
            local_max = fmaxf(local_max, __shfl_xor_sync(kFull, local_max, offset, group_size));
        }

        float scale = (local_max - local_min) / static_cast<float>(kMaxCode);
        // Degenerate group (all values identical): scale = 0 and zero_point = the constant value
        // reproduce it exactly on dequant (code * 0 + zero_point == zero_point).
        if (!(scale > 0.0f)) scale = 0.0f;
        const float zero_point = local_min;
        const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        int code_i = (scale > 0.0f) ? __float2int_rn((x - zero_point) * inv_scale) : 0;
        code_i = max(0, min(kMaxCode, code_i));
        if (!active) code_i = 0;

        // Neighbouring codes for byte packing, fetched by ALL lanes (uniform control flow).
        if constexpr (IS_INT4) {
            const int c1 = __shfl_down_sync(kFull, code_i, 1);
            if (active && (lane & 1) == 0) {   // even element: low nibble; the odd neighbour is the high nibble
                const int hi = (elem + 1 < head_dim) ? c1 : 0;
                vec_dst[elem >> 1] = static_cast<uint8_t>((code_i & 0x0F) | ((hi & 0x0F) << 4));
            }
        } else {
            const int c1 = __shfl_down_sync(kFull, code_i, 1);
            const int c2 = __shfl_down_sync(kFull, code_i, 2);
            const int c3 = __shfl_down_sync(kFull, code_i, 3);
            if (active && (lane & 3) == 0) {   // 4 codes/byte, element 4k in the lowest bits
                const int v1 = (elem + 1 < head_dim) ? c1 : 0;
                const int v2 = (elem + 2 < head_dim) ? c2 : 0;
                const int v3 = (elem + 3 < head_dim) ? c3 : 0;
                vec_dst[elem >> 2] = static_cast<uint8_t>((code_i & 0x03) | ((v1 & 0x03) << 2) |
                                                          ((v2 & 0x03) << 4) | ((v3 & 0x03) << 6));
            }
        }

        // One thread per group writes that group's (scale, zero_point).
        if (active && (elem % group_size) == 0) {
            const int g = elem / group_size;
            meta[g * 2 + 0] = scale;
            meta[g * 2 + 1] = zero_point;
        }
    }
}

__global__ void quantize_kv_kernel_fp16(
        const __half* __restrict__ src,
        uint8_t* __restrict__ dst,
        size_t dst_stride_bytes,
        int head_dim) {
    const int vector_idx = blockIdx.x;
    const int elem_idx = blockIdx.y * blockDim.x + threadIdx.x;
    if (elem_idx >= head_dim) return;
    __half* vec_dst = reinterpret_cast<__half*>(dst + static_cast<size_t>(vector_idx) * dst_stride_bytes);
    vec_dst[elem_idx] = src[static_cast<size_t>(vector_idx) * head_dim + elem_idx];
}

__global__ void dequantize_kv_kernel(
        const uint8_t* __restrict__ src,
        size_t src_stride_bytes,
        __half* __restrict__ dst,
        int head_dim,
        int group_size,
        KVPrecision precision) {
    const int vector_idx = blockIdx.x;
    const int elem_idx = blockIdx.y * blockDim.x + threadIdx.x;
    if (elem_idx >= head_dim) return;

    const uint8_t* vec_src = src + static_cast<size_t>(vector_idx) * src_stride_bytes;
    float value;
    if (precision == KVPrecision::FP16) {
        value = __half2float(reinterpret_cast<const __half*>(vec_src)[elem_idx]);
    } else {
        const size_t packed_bytes = packed_bytes_per_vector(precision, head_dim);
        const float* meta = reinterpret_cast<const float*>(vec_src + packed_bytes);
        value = dequantize_element(precision, vec_src, meta, elem_idx, group_size);
    }
    dst[static_cast<size_t>(vector_idx) * head_dim + elem_idx] = __float2half(value);
}

} // namespace

cudaError_t launch_quantize_kv(
        const __half* d_src,
        uint8_t* d_dst,
        size_t dst_stride_bytes,
        int num_vectors,
        int head_dim,
        int group_size,
        KVPrecision precision,
        cudaStream_t stream) {
    const char* err = nullptr;
    if (!validate_quant_layout(precision, head_dim, group_size, &err)) {
        return cudaErrorInvalidValue;
    }
    if (num_vectors <= 0) return cudaErrorInvalidValue;

    if (precision == KVPrecision::FP16) {
        constexpr int kThreads = 256;
        dim3 grid(num_vectors, (head_dim + kThreads - 1) / kThreads);
        quantize_kv_kernel_fp16<<<grid, kThreads, 0, stream>>>(d_src, d_dst, dst_stride_bytes, head_dim);
        return cudaGetLastError();
    }

    dim3 grid(num_vectors);        // one block per vector (see quantize_kv_kernel_impl)
    dim3 block(kQuantThreads);
    if (precision == KVPrecision::INT4) {
        quantize_kv_kernel_impl<true><<<grid, block, 0, stream>>>(d_src, d_dst, dst_stride_bytes, head_dim, group_size);
    } else {
        quantize_kv_kernel_impl<false><<<grid, block, 0, stream>>>(d_src, d_dst, dst_stride_bytes, head_dim, group_size);
    }
    return cudaGetLastError();
}

cudaError_t launch_dequantize_kv(
        const uint8_t* d_src,
        size_t src_stride_bytes,
        __half* d_dst,
        int num_vectors,
        int head_dim,
        int group_size,
        KVPrecision precision,
        cudaStream_t stream) {
    const char* err = nullptr;
    if (!validate_quant_layout(precision, head_dim, group_size, &err)) {
        return cudaErrorInvalidValue;
    }
    if (num_vectors <= 0) return cudaErrorInvalidValue;

    constexpr int kThreads = 256;
    dim3 grid(num_vectors, (head_dim + kThreads - 1) / kThreads);
    dequantize_kv_kernel<<<grid, kThreads, 0, stream>>>(
        d_src, src_stride_bytes, d_dst, head_dim, group_size, precision);
    return cudaGetLastError();
}

} // namespace hexcore::cuda
