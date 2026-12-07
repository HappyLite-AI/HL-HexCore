// tests/cuda/test_quantize_roundtrip.cu
//
// Direct test of the INT4/INT2 quantizer (src/cuda/quant_layout.cu) against the ORIGINAL input.
//
// Why this test exists: the attention tests compare the kernel with a CPU decode of the same packed
// bytes, so they cannot notice a quantizer that packs the wrong codes. That is exactly the bug the
// randomized fuzz found on a real T4 (odd elements received a neighbour's code). This test checks, for
// every supported group size, both precisions, several head dimensions and nasty data patterns:
//   1. round-trip error <= half a quantisation step of the element's own group (+ fp slack)
//   2. launch_dequantize_kv() output == CPU decode of the packed bytes (within fp16 rounding)
//   3. the significant output bytes do NOT depend on what the destination buffer held before
//      (run twice into buffers pre-filled with 0x00 and 0xFF: results must be identical)
//   4. bitwise determinism across repeated launches
//   5. constant (zero-range) groups reproduce their value exactly
// Build:  nvcc -std=c++17 -O2 -arch=sm_75 -Iinclude tests/cuda/test_quantize_roundtrip.cu src/cuda/quant_layout.cu -o t_quant
#include "hexcore/cuda/quant_layout.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace hexcore::cuda;

namespace {

long long g_checks = 0, g_failures = 0;
int g_printed = 0;

#define CUDA_OK(call)                                                                              \
    do {                                                                                           \
        cudaError_t e_ = (call);                                                                   \
        if (e_ != cudaSuccess) {                                                                   \
            std::printf("CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__, cudaGetErrorString(e_)); \
            std::exit(2);                                                                          \
        }                                                                                          \
    } while (0)

void fail(const std::string& msg) {
    ++g_failures;
    if (g_printed++ < 40) std::printf("  FAIL %s\n", msg.c_str());
}

// Bytes that carry information for one vector: the packed codes, then the (scale, zero) pairs that
// start at the padded offset packed_bytes_per_vector().
struct Layout {
    size_t code_bytes, meta_offset, meta_bytes, stride;
};

Layout layout_of(KVPrecision prec, int hd, int group) {
    Layout l;
    const int bits = (prec == KVPrecision::INT4) ? 4 : 2;
    l.code_bytes = (static_cast<size_t>(hd) * bits + 7) / 8;
    l.meta_offset = packed_bytes_per_vector(prec, hd);
    l.meta_bytes = static_cast<size_t>(hd / group) * 2 * sizeof(float);
    l.stride = bytes_per_token_vector(prec, hd, group);
    return l;
}

void decode(KVPrecision prec, int hd, int group, const uint8_t* vec, float* out) {
    const size_t packed = packed_bytes_per_vector(prec, hd);
    const float* meta = reinterpret_cast<const float*>(vec + packed);
    for (int i = 0; i < hd; ++i) {
        uint8_t code;
        if (prec == KVPrecision::INT4) { const uint8_t b = vec[i >> 1]; code = (i & 1) ? (b >> 4) : (b & 0x0F); }
        else { const uint8_t b = vec[i >> 2]; code = (b >> ((i & 3) * 2)) & 0x03; }
        const int g = i / group;
        out[i] = static_cast<float>(code) * meta[2 * g] + meta[2 * g + 1];
    }
}

std::vector<__half> make_data(const char* mode, int n, int hd, std::mt19937_64& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<__half> v(static_cast<size_t>(n) * hd);
    for (int t = 0; t < n; ++t) {
        __half* row = v.data() + static_cast<size_t>(t) * hd;
        const std::string m = mode;
        for (int i = 0; i < hd; ++i) {
            float x = nd(rng);
            if (m == "wide") x *= 100.f;
            else if (m == "tiny") x = x * 1e-3f;
            else if (m == "offset") x = x * 0.5f + 40.f;
            else if (m == "zeros") x = 0.f;
            else if (m == "constant") x = 1.5f;
            else if (m == "outlier") x = (i == (t * 7) % hd) ? 60.f : x * 0.1f;
            else if (m == "mixed") x = (i < hd / 2) ? 0.f : x;
            else if (m == "ramp") x = static_cast<float>(i) / static_cast<float>(hd) * 8.f - 4.f;
            row[i] = __float2half(x);
        }
    }
    return v;
}

void run_config(KVPrecision prec, int hd, int group, const char* mode, std::mt19937_64& rng) {
    const char* pn = (prec == KVPrecision::INT4) ? "INT4" : "INT2";
    char tag[160];
    std::snprintf(tag, sizeof(tag), "%s head_dim=%d group=%d data=%s", pn, hd, group, mode);
    const int n = 257;                                  // odd count: exercises the grid
    const Layout l = layout_of(prec, hd, group);
    const std::vector<__half> src = make_data(mode, n, hd, rng);
    const int levels = (prec == KVPrecision::INT4) ? 16 : 4;

    __half* d_src; uint8_t* d_dst; __half* d_deq;
    CUDA_OK(cudaMalloc(&d_src, src.size() * 2));
    CUDA_OK(cudaMalloc(&d_dst, static_cast<size_t>(n) * l.stride));
    CUDA_OK(cudaMalloc(&d_deq, src.size() * 2));
    CUDA_OK(cudaMemcpy(d_src, src.data(), src.size() * 2, cudaMemcpyHostToDevice));

    std::vector<uint8_t> out[3];
    const int fills[3] = {0x00, 0xFF, 0x5A};
    for (int run = 0; run < 3; ++run) {
        CUDA_OK(cudaMemset(d_dst, fills[run], static_cast<size_t>(n) * l.stride));
        CUDA_OK(launch_quantize_kv(d_src, d_dst, l.stride, n, hd, group, prec, 0));
        CUDA_OK(cudaDeviceSynchronize());
        out[run].resize(static_cast<size_t>(n) * l.stride);
        CUDA_OK(cudaMemcpy(out[run].data(), d_dst, out[run].size(), cudaMemcpyDeviceToHost));
    }
    // (3)+(4): only the significant bytes must match, whatever the buffer held before
    ++g_checks;
    for (int t = 0; t < n; ++t) {
        for (int r = 1; r < 3; ++r) {
            const uint8_t* a = out[0].data() + static_cast<size_t>(t) * l.stride;
            const uint8_t* b = out[r].data() + static_cast<size_t>(t) * l.stride;
            if (std::memcmp(a, b, l.code_bytes) != 0 || std::memcmp(a + l.meta_offset, b + l.meta_offset, l.meta_bytes) != 0) {
                fail(std::string(tag) + ": output depends on the destination's previous contents (vector " + std::to_string(t) +
                     ", fill 0x00 vs 0x" + (r == 1 ? "FF" : "5A") + ")");
                r = 3; t = n;
            }
        }
    }

    // (1) round trip against the ORIGINAL data; (5) constant groups exact
    ++g_checks;
    long long bad = 0;
    std::string first;
    std::vector<float> dq(hd);
    for (int t = 0; t < n; ++t) {
        decode(prec, hd, group, out[0].data() + static_cast<size_t>(t) * l.stride, dq.data());
        const __half* orig = src.data() + static_cast<size_t>(t) * hd;
        for (int g0 = 0; g0 < hd; g0 += group) {
            float lo = 1e30f, hi = -1e30f;
            for (int i = 0; i < group; ++i) { const float x = __half2float(orig[g0 + i]); lo = std::min(lo, x); hi = std::max(hi, x); }
            const double step = (static_cast<double>(hi) - lo) / (levels - 1);
            const double allowed = step / 2.0 * 1.001 + 1e-4 * (std::fabs(lo) + std::fabs(hi)) + 1e-6;
            for (int i = 0; i < group; ++i) {
                const float x = __half2float(orig[g0 + i]);
                const float y = dq[g0 + i];
                const bool const_group = (hi == lo);
                if (!std::isfinite(y) || std::fabs(y - x) > allowed || (const_group && y != x)) {
                    if (bad++ == 0) {
                        char buf[256];
                        std::snprintf(buf, sizeof(buf), "vector %d elem %d: input %g -> decoded %g (allowed %g, group range [%g, %g])",
                                      t, g0 + i, x, y, allowed, lo, hi);
                        first = buf;
                    }
                }
            }
        }
    }
    if (bad) fail(std::string(tag) + ": " + std::to_string(bad) + " elements outside half a quantisation step; first: " + first);

    // (2) the GPU dequantize kernel agrees with the CPU decode of the same bytes
    ++g_checks;
    CUDA_OK(cudaMemcpy(d_dst, out[0].data(), out[0].size(), cudaMemcpyHostToDevice));
    CUDA_OK(launch_dequantize_kv(d_dst, l.stride, d_deq, n, hd, group, prec, 0));
    CUDA_OK(cudaDeviceSynchronize());
    std::vector<__half> gpu_dq(src.size());
    CUDA_OK(cudaMemcpy(gpu_dq.data(), d_deq, gpu_dq.size() * 2, cudaMemcpyDeviceToHost));
    long long mism = 0;
    for (int t = 0; t < n && mism == 0; ++t) {
        decode(prec, hd, group, out[0].data() + static_cast<size_t>(t) * l.stride, dq.data());
        for (int i = 0; i < hd; ++i) {
            const float g = __half2float(gpu_dq[static_cast<size_t>(t) * hd + i]);
            if (!std::isfinite(g) || std::fabs(g - dq[i]) > 1e-3 + 1e-3 * std::fabs(dq[i])) {
                ++mism;
                fail(std::string(tag) + ": launch_dequantize_kv disagrees with the CPU decode at vector " + std::to_string(t) +
                     " elem " + std::to_string(i) + " (gpu " + std::to_string(g) + " vs cpu " + std::to_string(dq[i]) + ")");
                break;
            }
        }
    }
    CUDA_OK(cudaFree(d_src)); CUDA_OK(cudaFree(d_dst)); CUDA_OK(cudaFree(d_deq));
}

}  // namespace

int main(int argc, char** argv) {
    const bool quick = (argc > 1 && std::strcmp(argv[1], "--quick") == 0);   // fewer combinations (for sanitizers)
    int dev = 0;
    CUDA_OK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, dev));
    std::printf("Device: %s (sm_%d%d)%s\n", prop.name, prop.major, prop.minor, quick ? "  [quick]" : "");

    std::mt19937_64 rng(20260101);
    const int head_dims[] = {32, 36, 64, 100, 128, 132};
    const int groups[] = {1, 2, 4, 8, 16, 32};
    const char* modes[] = {"normal", "wide", "tiny", "offset", "zeros", "constant", "outlier", "mixed", "ramp"};
    int combos = 0;
    for (KVPrecision prec : {KVPrecision::INT4, KVPrecision::INT2}) {
        for (int hd : head_dims) {
            if (quick && hd != 128 && hd != 36) continue;
            for (int g : groups) {
                if (hd % g != 0) continue;
                if (quick && g != 1 && g != 4 && g != 32) continue;
                for (const char* m : modes) {
                    if (quick && std::strcmp(m, "normal") != 0 && std::strcmp(m, "constant") != 0 && std::strcmp(m, "outlier") != 0) continue;
                    run_config(prec, hd, g, m, rng);
                    ++combos;
                }
            }
        }
    }
    std::printf("%d (precision, head_dim, group, data) combinations tested\n", combos);
    std::printf("\n%s: %lld checks, %lld failures\n", g_failures == 0 ? "OK" : "FAILED", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
