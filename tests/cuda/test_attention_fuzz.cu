// tests/cuda/test_attention_fuzz.cu
//
// HARD test: randomized differential fuzzing + stress of the paged attention kernels against an
// independent CPU reference (double precision, written here from the layout spec).
//
//   ./test_attention_fuzz [--cases N] [--seed S] [--max-ctx T] [--only-case K]
//                         [--soak-seconds SEC] [--stress] [--verbose]
//
//   default           N random cases (seeded, reproducible: a failure prints "--seed S --only-case K")
//   --soak-seconds    keep running fresh random cases (new seeds) until the time is up
//   --stress          fixed hard scenarios: concurrent streams, 512-slot batch, 64k-token context,
//                     extreme/degenerate numerics, NaN blast-radius, rejection of illegal parameters
//
// Every random case randomises: precision (FP16/INT4/INT2), quant group size (1..32), block size
// (4..64), KV heads, GQA ratio (1..16, incl. non-powers of two), layers + target layer, number of
// sequence slots, an arbitrary ACTIVE subset in arbitrary order, lengths (0, 1, block edges, long),
// unallocated (-1) block-table tails, shuffled physical blocks, POISONED unused memory (NaN-pattern
// bytes: any stray read shows up), data scales/offsets/constant (zero-range) vectors, and the split-K
// partition count (single-CTA / auto / 2..128). For each case it checks decode AND chunked-prefill
// output against the CPU reference, bitwise run-to-run determinism, that inactive rows stay untouched,
// and that the quantizer round-trips finite data to finite values within one quantization step.
//
// Build:  nvcc -std=c++17 -O2 -arch=sm_75 -Iinclude tests/cuda/test_attention_fuzz.cu
//              src/cuda/paged_attention_kernel.cu src/cuda/quant_layout.cu
//              -L/usr/local/cuda/lib64/stubs -lcuda -o test_attention_fuzz
// Exit code 0 only if every check passed.
#include "hexcore/cuda/paged_attention_kernel.cuh"
#include "hexcore/cuda/quant_layout.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace hexcore::cuda;

namespace {

constexpr int kHD = 128;

#define CUDA_OK(call)                                                                              \
    do {                                                                                           \
        cudaError_t e_ = (call);                                                                   \
        if (e_ != cudaSuccess) {                                                                   \
            std::printf("CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__, cudaGetErrorString(e_)); \
            std::exit(2);                                                                          \
        }                                                                                          \
    } while (0)

struct Args {
    int cases = 200;
    uint64_t seed = 1;
    int max_ctx = 4096;
    int only_case = -1;
    double soak_seconds = 0.0;
    bool stress = false;
    bool verbose = false;
};

long long g_checks = 0, g_failures = 0;

const char* pname(KVPrecision p) { return p == KVPrecision::FP16 ? "FP16" : p == KVPrecision::INT4 ? "INT4" : "INT2"; }

// ------------------------------------------------------------------------------------------
// Case description
// ------------------------------------------------------------------------------------------
struct Case {
    KVPrecision prec = KVPrecision::FP16;
    int group = 32;
    int bs = 16;
    int kv = 2;
    int qhpg = 4;
    int layers = 1;
    int layer = 0;
    int slots = 1;
    std::vector<int> lens;      // per slot
    std::vector<int> active;    // slot ids, in launch order (distinct)
    int width = 1;              // block-table row width (blocks)
    int phys = 1;               // physical blocks in the arena
    float kscale = 1.f, qscale = 1.f, vscale = 1.f, voffset = 0.f;
    float const_prob = 0.f;     // probability a token vector is constant / partly zero
    int splits_req = 0;         // 1 = single CTA, 0 = auto, N>1 = request N
    float tol_scale = 1.f;      // loosen tolerance for deliberately extreme numerics
    uint64_t seed = 0;
    std::string tag = "random";

    int nq() const { return kv * qhpg; }
    size_t bpv() const { return bytes_per_token_vector(prec, kHD, group); }
    size_t stride() const { return static_cast<size_t>(bs) * bpv(); }
    int planes() const { return layers * kv * 2; }
    size_t bpb() const { return static_cast<size_t>(planes()) * stride(); }
    size_t arena_bytes() const { return static_cast<size_t>(phys) * bpb(); }
    int blocks_of(int len) const { return (len + bs - 1) / bs; }
    size_t smem_estimate() const {   // mirrors compute_shared_mem_bytes() in the kernel source
        size_t total = 4 * stride();
        total += static_cast<size_t>(qhpg) * kHD * sizeof(__half);
        total = (total + 3u) & ~size_t(3);
        total += 2ULL * kWarpsPerCta * qhpg * 32 * sizeof(float);
        total += 1ULL * kWarpsPerCta * qhpg * 32 * kElemsPerThread * sizeof(float);
        return total;
    }
    std::string describe() const {
        std::string s = tag + " " + pname(prec);
        if (prec != KVPrecision::FP16) s += "(g" + std::to_string(group) + ")";
        s += " bs=" + std::to_string(bs) + " kv=" + std::to_string(kv) + " qhpg=" + std::to_string(qhpg) +
             " layers=" + std::to_string(layers) + "/L" + std::to_string(layer) + " slots=" + std::to_string(slots) +
             " active=" + std::to_string(active.size()) + " width=" + std::to_string(width) +
             " splits_req=" + std::to_string(splits_req) + " lens=[";
        for (size_t i = 0; i < lens.size() && i < 8; ++i) s += (i ? "," : "") + std::to_string(lens[i]);
        if (lens.size() > 8) s += ",...";
        s += "]";
        return s;
    }
};

int g_optin_smem = 0;
int g_sm_count = 0;

template <class T>
T pick(std::mt19937_64& rng, std::initializer_list<T> xs) {
    return *(xs.begin() + (rng() % xs.size()));
}

double urand(std::mt19937_64& rng) { return static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0); }

// Budgets that keep one case in roughly a second of CPU time and a few hundred MB.
constexpr double kMaxVectors = 250000.0;       // sum(len) * kv * 2 : data generation + CPU unpack
constexpr double kMaxRefWork = 1.6e6;          // sum over active rows of len * num_q_heads : CPU reference
constexpr size_t kMaxArenaBytes = 320ull << 20;

bool within_budget(const Case& c) {
    double vecs = 0, ref = 0;
    for (int s = 0; s < c.slots; ++s) vecs += static_cast<double>(c.lens[s]) * c.kv * 2;
    for (int s : c.active) ref += static_cast<double>(c.lens[s]) * c.nq();
    return vecs <= kMaxVectors && ref <= kMaxRefWork && c.arena_bytes() <= kMaxArenaBytes &&
           c.smem_estimate() <= static_cast<size_t>(g_optin_smem);
}

void finalize_layout(Case& c, std::mt19937_64& rng) {
    int need_blocks = 0, max_blocks = 1;
    for (int len : c.lens) { need_blocks += c.blocks_of(len); max_blocks = std::max(max_blocks, c.blocks_of(len)); }
    c.width = max_blocks + static_cast<int>(rng() % 3);          // unused (-1) tail slots in the table
    c.phys = std::max(1, need_blocks + static_cast<int>(rng() % 5));  // spare physical blocks stay poisoned
}

bool gen_case(std::mt19937_64& rng, int max_ctx, Case& out) {
    for (int attempt = 0; attempt < 400; ++attempt) {
        Case c;
        c.prec = pick<KVPrecision>(rng, {KVPrecision::FP16, KVPrecision::INT4, KVPrecision::INT2});
        c.group = pick<int>(rng, {1, 2, 4, 8, 16, 32});
        if (c.prec == KVPrecision::FP16) c.group = 32;
        c.bs = pick<int>(rng, {4, 8, 16, 32, 64});
        c.kv = pick<int>(rng, {1, 2, 4, 8});
        c.qhpg = pick<int>(rng, {1, 2, 3, 4, 8, 16});
        if (c.kv * c.qhpg > 64) continue;
        c.layers = pick<int>(rng, {1, 2, 3});
        c.layer = static_cast<int>(rng() % c.layers);
        c.slots = 1 + static_cast<int>(rng() % 12);
        c.lens.assign(c.slots, 0);
        for (int s = 0; s < c.slots; ++s) {
            const int mode = static_cast<int>(rng() % 100);
            if (mode < 12) c.lens[s] = 0;
            else if (mode < 35) c.lens[s] = 1 + static_cast<int>(rng() % (2 * c.bs));
            else if (mode < 60) c.lens[s] = std::max(1, c.bs * (1 + static_cast<int>(rng() % 12)) + static_cast<int>(rng() % 3) - 1);
            else c.lens[s] = 1 + static_cast<int>(rng() % max_ctx);
        }
        std::vector<int> order(c.slots);
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        const int n_active = 1 + static_cast<int>(rng() % c.slots);
        c.active.assign(order.begin(), order.begin() + n_active);

        c.kscale = pick<float>(rng, {0.05f, 0.5f, 1.f, 4.f, 8.f});
        c.qscale = pick<float>(rng, {0.5f, 1.f, 3.f});
        c.vscale = pick<float>(rng, {0.5f, 1.f, 4.f});
        c.voffset = pick<float>(rng, {0.f, 0.f, 10.f, -25.f});
        c.const_prob = (rng() % 4 == 0) ? 0.3f : 0.f;
        c.splits_req = pick<int>(rng, {1, 0, 0, 2, 3, 5, 8, 17, 40, 128});
        c.seed = rng();

        // shrink lengths until the case fits the CPU/memory budget
        for (int shrink = 0; shrink < 12; ++shrink) {
            finalize_layout(c, rng);
            if (within_budget(c)) { out = c; return true; }
            for (int& len : c.lens) len = len / 2;
        }
    }
    return false;
}

// ------------------------------------------------------------------------------------------
// World: host arena image + CPU truth
// ------------------------------------------------------------------------------------------
struct Truth {                                   // dequantised K or V of one (slot, kv_head)
    std::vector<float> v;                        // len * 128
};

struct World {
    Case c;
    std::vector<int32_t> table;                  // slots * width (-1 = unallocated)
    std::vector<uint8_t> arena;                  // host image, POISONED where unused
    std::vector<Truth> truth;                    // [(slot*kv + h)*2 + isv]
    std::vector<float> q;                        // slots * nq * 128, already rounded to half
    long long quant_issues = 0;
    std::string quant_issue_msg;
};

void cpu_unpack(const Case& c, const uint8_t* vec, float* out) {
    const size_t packed = packed_bytes_per_vector(c.prec, kHD);
    if (c.prec == KVPrecision::FP16) {
        for (int i = 0; i < kHD; ++i) {
            __half h;
            std::memcpy(&h, vec + 2 * i, 2);
            out[i] = __half2float(h);
        }
        return;
    }
    const float* meta = reinterpret_cast<const float*>(vec + packed);
    for (int i = 0; i < kHD; ++i) {
        uint8_t code;
        if (c.prec == KVPrecision::INT4) {
            const uint8_t b = vec[i >> 1];
            code = (i & 1) ? (b >> 4) : (b & 0x0F);
        } else {
            const uint8_t b = vec[i >> 2];
            code = (b >> ((i & 3) * 2)) & 0x03;
        }
        const int g = i / c.group;
        out[i] = static_cast<float>(code) * meta[2 * g] + meta[2 * g + 1];
    }
}

size_t plane_off(const Case& c, int kv_head, bool is_v) {
    return kv_slice_offset(c.layer, kv_head, is_v, 0, c.kv, c.stride(), c.bpv());
}

World build_world(const Case& c) {
    World w;
    w.c = c;
    std::mt19937_64 rng(c.seed ^ 0xD1B54A32D192ED03ull);
    std::normal_distribution<float> nd(0.f, 1.f);

    // ---- block table: shuffled physical blocks, -1 for every unallocated slot -------------
    std::vector<int32_t> perm(c.phys);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    w.table.assign(static_cast<size_t>(c.slots) * c.width, -1);
    size_t next = 0;
    for (int s = 0; s < c.slots; ++s)
        for (int lb = 0; lb < c.blocks_of(c.lens[s]); ++lb) w.table[static_cast<size_t>(s) * c.width + lb] = perm[next++];

    // Poison: 0x7E bytes = NaN as fp16, and a huge finite float as quantiser scale/zero.
    w.arena.assign(c.arena_bytes(), 0x7E);

    int maxlen = 1;
    for (int len : c.lens) maxlen = std::max(maxlen, len);
    __half* d_src = nullptr;
    uint8_t* d_dst = nullptr;
    CUDA_OK(cudaMalloc(&d_src, static_cast<size_t>(maxlen) * kHD * sizeof(__half)));
    CUDA_OK(cudaMalloc(&d_dst, static_cast<size_t>(maxlen) * c.bpv()));

    w.truth.assign(static_cast<size_t>(c.slots) * c.kv * 2, {});
    std::vector<__half> src;
    std::vector<uint8_t> packed;
    for (int s = 0; s < c.slots; ++s) {
        const int len = c.lens[s];
        if (len == 0) continue;
        for (int h = 0; h < c.kv; ++h) {
            for (int isv = 0; isv < 2; ++isv) {
                const float scale = isv ? c.vscale : c.kscale;
                const float offset = isv ? c.voffset : 0.f;
                src.assign(static_cast<size_t>(len) * kHD, __float2half(0.f));
                for (int t = 0; t < len; ++t) {
                    __half* row = src.data() + static_cast<size_t>(t) * kHD;
                    if (c.const_prob > 0.f && urand(rng) < c.const_prob) {
                        const float cv = pick<float>(rng, {0.f, 0.f, 1.f, -3.f}) + offset;   // zero-range vectors
                        for (int i = 0; i < kHD; ++i) row[i] = __float2half(cv);
                    } else {
                        for (int i = 0; i < kHD; ++i) row[i] = __float2half(scale * nd(rng) + offset);
                        if (c.const_prob > 0.f && urand(rng) < 0.3) {                          // some 32-wide chunks constant
                            const int chunk = static_cast<int>(rng() % (kHD / 32)) * 32;
                            for (int i = 0; i < 32; ++i) row[chunk + i] = __float2half(offset);
                        }
                    }
                }
                packed.assign(static_cast<size_t>(len) * c.bpv(), 0);
                if (c.prec == KVPrecision::FP16) {
                    std::memcpy(packed.data(), src.data(), packed.size());
                } else {
                    CUDA_OK(cudaMemcpy(d_src, src.data(), src.size() * sizeof(__half), cudaMemcpyHostToDevice));
                    CUDA_OK(launch_quantize_kv(d_src, d_dst, c.bpv(), len, kHD, c.group, c.prec, 0));
                    CUDA_OK(cudaDeviceSynchronize());
                    CUDA_OK(cudaMemcpy(packed.data(), d_dst, packed.size(), cudaMemcpyDeviceToHost));
                }
                Truth& tr = w.truth[(static_cast<size_t>(s) * c.kv + h) * 2 + isv];
                tr.v.assign(static_cast<size_t>(len) * kHD, 0.f);
                for (int t = 0; t < len; ++t) {
                    const uint8_t* vec = packed.data() + static_cast<size_t>(t) * c.bpv();
                    float* dq = tr.v.data() + static_cast<size_t>(t) * kHD;
                    cpu_unpack(c, vec, dq);
                    // quantiser sanity: finite in => finite out, and within one quantisation step per group
                    if (c.prec != KVPrecision::FP16) {
                        const int levels = (c.prec == KVPrecision::INT4) ? 16 : 4;
                        const __half* orig = src.data() + static_cast<size_t>(t) * kHD;
                        for (int g0 = 0; g0 < kHD; g0 += c.group) {
                            float lo = 1e30f, hi = -1e30f;
                            for (int i = 0; i < c.group; ++i) {
                                const float x = __half2float(orig[g0 + i]);
                                lo = std::min(lo, x); hi = std::max(hi, x);
                            }
                            const double allowed = (hi - lo) / (levels - 1) + 2e-3 * (std::fabs(lo) + std::fabs(hi)) + 1e-3;
                            for (int i = 0; i < c.group; ++i) {
                                const float x = __half2float(orig[g0 + i]);
                                const float y = dq[g0 + i];
                                if (!std::isfinite(y) || std::fabs(y - x) > allowed) {
                                    if (w.quant_issues++ == 0)
                                        w.quant_issue_msg = "slot " + std::to_string(s) + " head " + std::to_string(h) + (isv ? " V" : " K") +
                                                            " token " + std::to_string(t) + " elem " + std::to_string(g0 + i) +
                                                            ": input " + std::to_string(x) + " -> dequantised " + std::to_string(y) +
                                                            " (allowed error " + std::to_string(allowed) + ", group range [" +
                                                            std::to_string(lo) + "," + std::to_string(hi) + "])";
                                }
                            }
                        }
                    }
                    const int lb = t / c.bs, tib = t % c.bs;
                    const int32_t pb = w.table[static_cast<size_t>(s) * c.width + lb];
                    std::memcpy(w.arena.data() + static_cast<size_t>(pb) * c.bpb() + plane_off(c, h, isv != 0) + static_cast<size_t>(tib) * c.bpv(),
                                vec, c.bpv());
                }
            }
        }
    }
    CUDA_OK(cudaFree(d_src));
    CUDA_OK(cudaFree(d_dst));

    w.q.resize(static_cast<size_t>(c.slots) * c.nq() * kHD);
    for (float& x : w.q) x = __half2float(__float2half(c.qscale * nd(rng)));
    return w;
}

// CPU reference: softmax(q . K^T / sqrt(128)) V over `len` tokens, in double.
void cpu_attention(const World& w, const float* qvec, int slot, int q_head, int len, float* out) {
    const Case& c = w.c;
    const int h = q_head / c.qhpg;
    if (len <= 0) { for (int i = 0; i < kHD; ++i) out[i] = 0.f; return; }
    const auto& K = w.truth[(static_cast<size_t>(slot) * c.kv + h) * 2 + 0].v;
    const auto& V = w.truth[(static_cast<size_t>(slot) * c.kv + h) * 2 + 1].v;
    const double scale = 1.0 / std::sqrt(static_cast<double>(kHD));
    std::vector<double> sc(len);
    double mx = -1e300;
    for (int t = 0; t < len; ++t) {
        double d = 0;
        for (int i = 0; i < kHD; ++i) d += static_cast<double>(qvec[i]) * K[static_cast<size_t>(t) * kHD + i];
        sc[t] = d * scale;
        if (sc[t] > mx) mx = sc[t];
    }
    double sum = 0;
    for (int t = 0; t < len; ++t) { sc[t] = std::exp(sc[t] - mx); sum += sc[t]; }
    for (int i = 0; i < kHD; ++i) {
        double a = 0;
        for (int t = 0; t < len; ++t) a += sc[t] * V[static_cast<size_t>(t) * kHD + i];
        out[i] = static_cast<float>(a / sum);
    }
}

// ------------------------------------------------------------------------------------------
// Device mirror + launch helpers
// ------------------------------------------------------------------------------------------
struct Dev {
    uint8_t* arena = nullptr;
    int32_t* table = nullptr;
    int32_t* ntok = nullptr;
    __half* q = nullptr;
    int32_t* active = nullptr;
    size_t q_elems = 0;
    void release() {
        cudaFree(arena); cudaFree(table); cudaFree(ntok); cudaFree(q); cudaFree(active);
        arena = nullptr; table = nullptr; ntok = nullptr; q = nullptr; active = nullptr;
    }
};

Dev upload(const World& w) {
    const Case& c = w.c;
    Dev d;
    d.q_elems = w.q.size();
    CUDA_OK(cudaMalloc(&d.arena, w.arena.size()));
    CUDA_OK(cudaMemcpy(d.arena, w.arena.data(), w.arena.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMalloc(&d.table, w.table.size() * 4));
    CUDA_OK(cudaMemcpy(d.table, w.table.data(), w.table.size() * 4, cudaMemcpyHostToDevice));
    std::vector<int32_t> ntok(c.lens.begin(), c.lens.end());
    CUDA_OK(cudaMalloc(&d.ntok, ntok.size() * 4));
    CUDA_OK(cudaMemcpy(d.ntok, ntok.data(), ntok.size() * 4, cudaMemcpyHostToDevice));
    std::vector<__half> qh(w.q.size());
    for (size_t i = 0; i < qh.size(); ++i) qh[i] = __float2half(w.q[i]);
    CUDA_OK(cudaMalloc(&d.q, qh.size() * 2));
    CUDA_OK(cudaMemcpy(d.q, qh.data(), qh.size() * 2, cudaMemcpyHostToDevice));
    std::vector<int32_t> act(c.active.begin(), c.active.end());
    CUDA_OK(cudaMalloc(&d.active, act.size() * 4));
    CUDA_OK(cudaMemcpy(d.active, act.data(), act.size() * 4, cudaMemcpyHostToDevice));
    return d;
}

PagedAttentionCommonParams make_common(const World& w, const Dev& d) {
    const Case& c = w.c;
    PagedAttentionCommonParams p{};
    p.kv_arena_base = d.arena;
    p.block_table.block_ids = d.table;
    p.block_table.seq_num_tokens = d.ntok;
    p.block_table.max_logical_blocks_per_seq = c.width;
    p.bytes_per_block = c.bpb();
    p.layer_head_stride = c.stride();
    p.layer = c.layer;
    p.num_layers = c.layers;
    p.num_kv_heads = c.kv;
    p.num_q_heads = c.nq();
    p.head_dim = kHD;
    p.block_size = c.bs;
    p.quant_group_size = c.group;
    p.precision = c.prec;
    p.scale = 1.0f / std::sqrt(static_cast<float>(kHD));
    p.kv_arena_tensor_map = nullptr;
    return p;
}

// Comparison with a mixed absolute/relative tolerance; NaN is expected exactly where the reference has NaN.
struct Cmp {
    bool ok = true;
    double worst = 0.0;       // worst |err| / tolerance (<= 1 passes)
    std::string where;
    void add(float got, float ref, double tol_scale, const std::string& what) {
        double ratio;
        if (std::isnan(ref)) ratio = std::isnan(got) ? 0.0 : 1e9;
        else if (!std::isfinite(got)) ratio = 1e9;
        else ratio = std::fabs(static_cast<double>(got) - ref) / ((2e-3 + 3e-3 * std::fabs(ref)) * tol_scale);
        if (ratio > worst) { worst = ratio; if (ratio > 1.0) where = what + " got=" + std::to_string(got) + " ref=" + std::to_string(ref); }
        if (ratio > 1.0) ok = false;
    }
};

bool fail(const Case& c, const std::string& msg, const Args& a, int idx) {
    ++g_failures;
    std::printf("  FAIL [case %d] %s\n        %s\n        reproduce: --seed %llu --only-case %d --max-ctx %d\n", idx, c.describe().c_str(),
                msg.c_str(), static_cast<unsigned long long>(a.seed), idx, a.max_ctx);
    return false;
}

// Runs one case: decode (+ determinism) and chunked prefill. Returns true if everything passed.
bool run_case(const Case& c, const Args& a, int idx) {
    World w = build_world(c);
    ++g_checks;
    if (w.quant_issues > 0) { fail(c, "quantiser round-trip: " + std::to_string(w.quant_issues) + " bad values; first: " + w.quant_issue_msg, a, idx); }
    const bool quant_ok = (w.quant_issues == 0);

    Dev d = upload(w);
    const int A = static_cast<int>(c.active.size());
    const int nq = c.nq();
    const size_t out_elems = d.q_elems;
    __half* d_out = nullptr;
    CUDA_OK(cudaMalloc(&d_out, out_elems * 2));

    PagedAttentionDecodeParams dp{};
    dp.q = d.q; dp.out = d_out; dp.seq_indices = d.active; dp.num_active_seqs = A;
    dp.common = make_common(w, d);
    float* ws = nullptr;
    if (c.splits_req != 1) {
        const size_t ws_bytes = paged_attention_decode_workspace_bytes(A, nq, kHD, kMaxDecodeSplits);
        CUDA_OK(cudaMalloc(&ws, ws_bytes));
        dp.split_workspace = ws; dp.split_workspace_bytes = ws_bytes; dp.num_splits = c.splits_req;
    }
    const int eff = paged_attention_decode_effective_splits(dp);

    bool ok = true;
    auto run_decode = [&](std::vector<__half>& host_out) -> cudaError_t {
        CUDA_OK(cudaMemset(d_out, 0xFF, out_elems * 2));
        const cudaError_t r = launch_paged_attention_decode(dp, 0);
        if (r != cudaSuccess) return r;
        CUDA_OK(cudaDeviceSynchronize());
        host_out.resize(out_elems);
        CUDA_OK(cudaMemcpy(host_out.data(), d_out, out_elems * 2, cudaMemcpyDeviceToHost));
        return cudaSuccess;
    };
    std::vector<__half> got1, got2;
    const cudaError_t r1 = run_decode(got1);
    ++g_checks;
    if (r1 != cudaSuccess) {
        ok = fail(c, std::string("decode launch returned ") + cudaGetErrorString(r1), a, idx);
    } else {
        // (1) numerics vs CPU reference + inactive rows untouched
        Cmp cmp;
        std::vector<char> is_active(c.slots, 0);
        for (int s : c.active) is_active[s] = 1;
        std::vector<float> ref(kHD);
        for (int s = 0; s < c.slots; ++s) {
            for (int qh = 0; qh < nq; ++qh) {
                const size_t base = (static_cast<size_t>(s) * nq + qh) * kHD;
                if (!is_active[s]) {
                    for (int i = 0; i < kHD; ++i) cmp.add(__half2float(got1[base + i]), std::nanf(""), 1.0, "inactive-row-touched");
                    continue;
                }
                cpu_attention(w, w.q.data() + base, s, qh, c.lens[s], ref.data());
                for (int i = 0; i < kHD; ++i)
                    cmp.add(__half2float(got1[base + i]), ref[i], c.tol_scale,
                            "decode slot " + std::to_string(s) + " qhead " + std::to_string(qh) + " elem " + std::to_string(i));
            }
        }
        ++g_checks;
        if (!cmp.ok) ok = fail(c, "decode mismatch (effective splits=" + std::to_string(eff) + "): " + cmp.where, a, idx);

        // (2) forced split counts must actually take the split path
        if (c.splits_req > 1) {
            ++g_checks;
            const int expect = std::max(1, std::min<int>(c.splits_req, std::min(c.width, kMaxDecodeSplits)));
            if (eff != expect) ok = fail(c, "effective splits " + std::to_string(eff) + " != expected " + std::to_string(expect), a, idx);
        }

        // (3) bitwise determinism
        if (run_decode(got2) == cudaSuccess) {
            ++g_checks;
            if (std::memcmp(got1.data(), got2.data(), got1.size() * 2) != 0) ok = fail(c, "decode is not bitwise deterministic across two identical launches", a, idx);
        }
    }

    // (4) chunked prefill: random (slot, position) rows
    {
        std::vector<int> pslots, ppos;
        std::mt19937_64 rng(c.seed ^ 0x5851F42D4C957F2Dull);
        std::vector<int> candidates;
        for (int s : c.active) if (c.lens[s] > 0) candidates.push_back(s);
        const int R = candidates.empty() ? 0 : 1 + static_cast<int>(rng() % std::min<size_t>(6, candidates.size() * 2));
        for (int i = 0; i < R; ++i) {
            const int s = candidates[rng() % candidates.size()];
            pslots.push_back(s);
            ppos.push_back(static_cast<int>(rng() % c.lens[s]));
        }
        if (R > 0) {
            std::vector<float> pq(static_cast<size_t>(R) * nq * kHD);
            std::normal_distribution<float> nd(0.f, 1.f);
            for (float& x : pq) x = __half2float(__float2half(c.qscale * nd(rng)));
            std::vector<__half> pqh(pq.size());
            for (size_t i = 0; i < pq.size(); ++i) pqh[i] = __float2half(pq[i]);
            int32_t *d_ps, *d_pp; __half *d_pq, *d_po;
            CUDA_OK(cudaMalloc(&d_ps, R * 4)); CUDA_OK(cudaMalloc(&d_pp, R * 4));
            CUDA_OK(cudaMemcpy(d_ps, pslots.data(), R * 4, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_pp, ppos.data(), R * 4, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMalloc(&d_pq, pqh.size() * 2)); CUDA_OK(cudaMalloc(&d_po, pqh.size() * 2));
            CUDA_OK(cudaMemcpy(d_pq, pqh.data(), pqh.size() * 2, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemset(d_po, 0xFF, pqh.size() * 2));
            PagedAttentionPrefillChunkParams pp{};
            pp.q = d_pq; pp.out = d_po; pp.seq_indices = d_ps; pp.query_abs_pos = d_pp; pp.num_active_queries = R;
            pp.common = make_common(w, d);
            const cudaError_t rp = launch_paged_attention_prefill_chunk(pp, 0);
            ++g_checks;
            if (rp != cudaSuccess) {
                ok = fail(c, std::string("prefill launch returned ") + cudaGetErrorString(rp), a, idx);
            } else {
                CUDA_OK(cudaDeviceSynchronize());
                std::vector<__half> pgot(pqh.size());
                CUDA_OK(cudaMemcpy(pgot.data(), d_po, pgot.size() * 2, cudaMemcpyDeviceToHost));
                Cmp cmp;
                std::vector<float> ref(kHD);
                for (int i = 0; i < R; ++i)
                    for (int qh = 0; qh < nq; ++qh) {
                        const size_t base = (static_cast<size_t>(i) * nq + qh) * kHD;
                        cpu_attention(w, pq.data() + base, pslots[i], qh, ppos[i] + 1, ref.data());
                        for (int e = 0; e < kHD; ++e)
                            cmp.add(__half2float(pgot[base + e]), ref[e], c.tol_scale,
                                    "prefill row " + std::to_string(i) + " (slot " + std::to_string(pslots[i]) + ", pos " + std::to_string(ppos[i]) + ") qhead " + std::to_string(qh) + " elem " + std::to_string(e));
                    }
                ++g_checks;
                if (!cmp.ok) ok = fail(c, "prefill mismatch: " + cmp.where, a, idx);
            }
            cudaFree(d_ps); cudaFree(d_pp); cudaFree(d_pq); cudaFree(d_po);
        }
    }

    cudaFree(ws);
    cudaFree(d_out);
    d.release();
    return ok && quant_ok;
}

// ------------------------------------------------------------------------------------------
// Fixed hard scenarios
// ------------------------------------------------------------------------------------------
Case explicit_case(KVPrecision prec, int bs, int kv, int qhpg, int slots, std::vector<int> lens, uint64_t seed, const char* tag) {
    Case c;
    c.prec = prec; c.group = 32;
    c.bs = bs; c.kv = kv; c.qhpg = qhpg; c.layers = 2; c.layer = 1; c.slots = slots; c.lens = std::move(lens);
    c.active.resize(slots);
    std::iota(c.active.begin(), c.active.end(), 0);
    c.seed = seed; c.tag = tag;
    std::mt19937_64 rng(seed);
    finalize_layout(c, rng);
    return c;
}

void expect_invalid(const char* what, const PagedAttentionDecodeParams& p) {
    ++g_checks;
    const cudaError_t r = launch_paged_attention_decode(p, 0);
    if (r != cudaErrorInvalidValue) {
        ++g_failures;
        std::printf("  FAIL [stress] %s: expected cudaErrorInvalidValue, got %s\n", what, cudaGetErrorString(r));
    }
    (void)cudaGetLastError();
}

void stress_concurrent_streams() {
    std::printf("[stress] concurrent streams: 8 streams x 40 iterations on shared read-only KV state\n");
    for (KVPrecision prec : {KVPrecision::FP16, KVPrecision::INT4}) {
        Case c = explicit_case(prec, 16, 4, 4, 8, {3000, 1, 2047, 4000, 17, 2500, 999, 3500}, 777, "streams");
        World w = build_world(c);
        Dev d = upload(w);
        const int A = c.slots, nq = c.nq();
        const size_t out_elems = d.q_elems;
        constexpr int kStreams = 8;
        cudaStream_t st[kStreams];
        __half* out[kStreams];
        float* ws[kStreams];
        const int req[kStreams] = {1, 0, 2, 3, 8, 16, 0, 40};
        PagedAttentionDecodeParams dp[kStreams];
        const size_t ws_bytes = paged_attention_decode_workspace_bytes(A, nq, kHD, kMaxDecodeSplits);
        for (int i = 0; i < kStreams; ++i) {
            CUDA_OK(cudaStreamCreateWithFlags(&st[i], cudaStreamNonBlocking));
            CUDA_OK(cudaMalloc(&out[i], out_elems * 2));
            CUDA_OK(cudaMalloc(&ws[i], ws_bytes));
            dp[i] = PagedAttentionDecodeParams{};
            dp[i].q = d.q; dp[i].out = out[i]; dp[i].seq_indices = d.active; dp[i].num_active_seqs = A;
            dp[i].common = make_common(w, d);
            if (req[i] != 1) { dp[i].split_workspace = ws[i]; dp[i].split_workspace_bytes = ws_bytes; }
            dp[i].num_splits = req[i];
        }
        // baseline: each configuration run alone
        std::vector<std::vector<__half>> base(kStreams, std::vector<__half>(out_elems));
        for (int i = 0; i < kStreams; ++i) {
            CUDA_OK(cudaMemset(out[i], 0xFF, out_elems * 2));
            CUDA_OK(launch_paged_attention_decode(dp[i], st[i]));
            CUDA_OK(cudaStreamSynchronize(st[i]));
            CUDA_OK(cudaMemcpy(base[i].data(), out[i], out_elems * 2, cudaMemcpyDeviceToHost));
        }
        // correctness of the baseline against the CPU reference (one full comparison)
        Cmp cmp;
        std::vector<float> ref(kHD);
        for (int s = 0; s < A; ++s)
            for (int qh = 0; qh < nq; ++qh) {
                const size_t b = (static_cast<size_t>(s) * nq + qh) * kHD;
                cpu_attention(w, w.q.data() + b, s, qh, c.lens[s], ref.data());
                for (int i = 0; i < kHD; ++i) cmp.add(__half2float(base[0][b + i]), ref[i], 1.0, "streams baseline slot " + std::to_string(s));
            }
        ++g_checks;
        if (!cmp.ok) { ++g_failures; std::printf("  FAIL [stress] concurrent-stream baseline (%s): %s\n", pname(prec), cmp.where.c_str()); }
        // hammer: all streams launch repeatedly, interleaved, no host sync between iterations
        for (int it = 0; it < 40; ++it)
            for (int i = 0; i < kStreams; ++i) {
                CUDA_OK(cudaMemsetAsync(out[i], 0xFF, out_elems * 2, st[i]));
                CUDA_OK(launch_paged_attention_decode(dp[i], st[i]));
            }
        CUDA_OK(cudaDeviceSynchronize());
        for (int i = 0; i < kStreams; ++i) {
            std::vector<__half> now(out_elems);
            CUDA_OK(cudaMemcpy(now.data(), out[i], out_elems * 2, cudaMemcpyDeviceToHost));
            ++g_checks;
            if (std::memcmp(now.data(), base[i].data(), out_elems * 2) != 0) {
                ++g_failures;
                std::printf("  FAIL [stress] %s stream %d (splits_req=%d): output after 40 concurrent iterations differs bitwise from the solo run\n", pname(prec), i, req[i]);
            }
        }
        for (int i = 0; i < kStreams; ++i) { cudaStreamDestroy(st[i]); cudaFree(out[i]); cudaFree(ws[i]); }
        d.release();
    }
}

void stress_scenarios(const Args& a) {
    std::printf("[stress] large batch: 512 sequence slots\n");
    for (KVPrecision prec : {KVPrecision::FP16, KVPrecision::INT4, KVPrecision::INT2}) {
        std::mt19937_64 rng(4242);
        std::vector<int> lens(512);
        for (int& l : lens) l = 1 + static_cast<int>(rng() % 96);
        Case c = explicit_case(prec, 16, 2, 4, 512, lens, 4242, "batch512");
        if (run_case(c, a, -1)) std::printf("  ok   %s\n", c.describe().c_str());
    }

    std::printf("[stress] long context: 65536 tokens (FP16), 32768 (INT4), 16384 (INT2)\n");
    {
        Case c = explicit_case(KVPrecision::FP16, 16, 2, 4, 1, {65536}, 11, "ctx64k");
        c.splits_req = 0;
        if (run_case(c, a, -1)) std::printf("  ok   %s\n", c.describe().c_str());
        c.splits_req = 128;
        if (run_case(c, a, -1)) std::printf("  ok   %s\n", c.describe().c_str());
        c.splits_req = 1;
        if (run_case(c, a, -1)) std::printf("  ok   %s\n", c.describe().c_str());
        Case c4 = explicit_case(KVPrecision::INT4, 32, 2, 4, 1, {32768}, 12, "ctx32k");
        if (run_case(c4, a, -1)) std::printf("  ok   %s\n", c4.describe().c_str());
        Case c2 = explicit_case(KVPrecision::INT2, 64, 2, 4, 1, {16384}, 13, "ctx16k");
        if (run_case(c2, a, -1)) std::printf("  ok   %s\n", c2.describe().c_str());
    }

    std::printf("[stress] extreme / degenerate numerics\n");
    for (KVPrecision prec : {KVPrecision::FP16, KVPrecision::INT4, KVPrecision::INT2}) {
        struct Mode { const char* name; float k, q, v, off, cp; float tol; };
        const Mode modes[] = {
            {"huge-logits", 40.f, 3.f, 1.f, 0.f, 0.f, 4.f},     // peaky softmax, |logit| in the hundreds
            {"zero-keys", 0.f, 1.f, 1.f, 0.f, 0.f, 1.f},         // every score equal -> uniform average
            {"zero-queries", 1.f, 0.f, 1.f, 0.f, 0.f, 1.f},
            {"large-values", 1.f, 1.f, 100.f, 500.f, 0.f, 2.f},  // big magnitudes, big offset
            {"constant-vectors", 1.f, 1.f, 1.f, 5.f, 0.9f, 1.f}, // ~all vectors zero-range
        };
        for (const Mode& m : modes) {
            Case c = explicit_case(prec, 16, 2, 4, 3, {300, 1500, 40}, 99, m.name);
            c.kscale = m.k; c.qscale = m.q; c.vscale = m.v; c.voffset = m.off; c.const_prob = m.cp; c.tol_scale = m.tol;
            for (int req : {1, 0, 8}) {
                c.splits_req = req;
                if (run_case(c, a, -1)) std::printf("  ok   %s\n", c.describe().c_str());
            }
        }
    }

    std::printf("[stress] NaN blast radius: one NaN V vector must poison ONLY its own (sequence, KV head group)\n");
    {
        Case c = explicit_case(KVPrecision::FP16, 16, 2, 4, 3, {200, 300, 150}, 31337, "nan-isolation");
        World w = build_world(c);
        const int bad_slot = 1, bad_head = 1, bad_tok = 123;
        Truth& tv = w.truth[(static_cast<size_t>(bad_slot) * c.kv + bad_head) * 2 + 1];
        for (int i = 0; i < kHD; ++i) tv.v[static_cast<size_t>(bad_tok) * kHD + i] = std::nanf("");
        const int lb = bad_tok / c.bs, tib = bad_tok % c.bs;
        const int32_t pblk = w.table[static_cast<size_t>(bad_slot) * c.width + lb];
        uint8_t* dst = w.arena.data() + static_cast<size_t>(pblk) * c.bpb() + plane_off(c, bad_head, true) + static_cast<size_t>(tib) * c.bpv();
        for (int i = 0; i < kHD; ++i) { const __half nanh = __float2half(std::nanf("")); std::memcpy(dst + 2 * i, &nanh, 2); }
        for (int req : {1, 0, 8}) {
            Case cc = c; cc.splits_req = req;
            w.c = cc;
            Dev d = upload(w);
            __half* d_out; CUDA_OK(cudaMalloc(&d_out, d.q_elems * 2)); CUDA_OK(cudaMemset(d_out, 0xFF, d.q_elems * 2));
            PagedAttentionDecodeParams dp{};
            dp.q = d.q; dp.out = d_out; dp.seq_indices = d.active; dp.num_active_seqs = cc.slots; dp.common = make_common(w, d);
            float* ws = nullptr;
            if (req != 1) {
                const size_t wb = paged_attention_decode_workspace_bytes(cc.slots, cc.nq(), kHD, kMaxDecodeSplits);
                CUDA_OK(cudaMalloc(&ws, wb)); dp.split_workspace = ws; dp.split_workspace_bytes = wb; dp.num_splits = req;
            }
            CUDA_OK(launch_paged_attention_decode(dp, 0));
            CUDA_OK(cudaDeviceSynchronize());
            std::vector<__half> got(d.q_elems);
            CUDA_OK(cudaMemcpy(got.data(), d_out, got.size() * 2, cudaMemcpyDeviceToHost));
            Cmp cmp;
            std::vector<float> ref(kHD);
            for (int s = 0; s < cc.slots; ++s)
                for (int qh = 0; qh < cc.nq(); ++qh) {
                    const size_t b = (static_cast<size_t>(s) * cc.nq() + qh) * kHD;
                    cpu_attention(w, w.q.data() + b, s, qh, cc.lens[s], ref.data());   // NaN exactly for slot 1, q heads of KV head 1
                    for (int i = 0; i < kHD; ++i)
                        cmp.add(__half2float(got[b + i]), ref[i], 1.0, "nan-isolation slot " + std::to_string(s) + " qhead " + std::to_string(qh));
                }
            ++g_checks;
            if (!cmp.ok) { ++g_failures; std::printf("  FAIL [stress] NaN blast radius (splits_req=%d): %s\n", req, cmp.where.c_str()); }
            else std::printf("  ok   nan-isolation splits_req=%d\n", req);
            cudaFree(d_out); cudaFree(ws); d.release();
        }
    }

    std::printf("[stress] illegal parameters must be rejected with cudaErrorInvalidValue\n");
    {
        Case c = explicit_case(KVPrecision::INT4, 16, 2, 4, 2, {50, 60}, 5, "reject");
        World w = build_world(c);
        Dev d = upload(w);
        __half* d_out; CUDA_OK(cudaMalloc(&d_out, d.q_elems * 2));
        PagedAttentionDecodeParams good{};
        good.q = d.q; good.out = d_out; good.seq_indices = d.active; good.num_active_seqs = 2; good.common = make_common(w, d);
        ++g_checks;
        if (launch_paged_attention_decode(good, 0) != cudaSuccess) { ++g_failures; std::printf("  FAIL [stress] the baseline for the rejection tests is itself rejected\n"); }
        CUDA_OK(cudaDeviceSynchronize());
        PagedAttentionDecodeParams p{};
        p = good; p.common.head_dim = 64;                 expect_invalid("head_dim=64 (only 128 is supported)", p);
        p = good; p.common.head_dim = 256;                expect_invalid("head_dim=256", p);
        p = good; p.common.quant_group_size = 3;          expect_invalid("group_size=3 (not a power of two)", p);
        p = good; p.common.quant_group_size = 64;         expect_invalid("group_size=64 (> kMaxQuantGroupSize)", p);
        p = good; p.common.quant_group_size = 0;          expect_invalid("group_size=0", p);
        p = good; p.common.num_q_heads = c.kv * 17;       expect_invalid("17 query heads per KV head (> kMaxQueryHeadsPerKVHead)", p);
        p = good; p.common.num_q_heads = c.kv * 4 + 1;    expect_invalid("num_q_heads not a multiple of num_kv_heads", p);
        p = good; p.common.num_kv_heads = 0;              expect_invalid("num_kv_heads=0", p);
        p = good; p.common.block_size = -16;              expect_invalid("negative block_size", p);
        p = good; p.common.block_size = 5000;             expect_invalid("block_size > 4096", p);
        p = good; p.num_active_seqs = 0;                  expect_invalid("num_active_seqs=0", p);
        p = good; p.num_active_seqs = -3;                 expect_invalid("num_active_seqs<0", p);
        p = good; p.seq_indices = nullptr;                expect_invalid("seq_indices=null", p);
        p = good; p.out = nullptr;                        expect_invalid("out=null", p);
        p = good; p.common.block_table.block_ids = nullptr; expect_invalid("block_ids=null", p);
        p = good; p.common.block_table.seq_num_tokens = nullptr; expect_invalid("seq_num_tokens=null", p);
        p = good; p.common.precision = static_cast<KVPrecision>(7); expect_invalid("unknown precision enum", p);
        p = good; p.common.scale = -1.f;                  expect_invalid("negative scale", p);
        p = good; p.common.scale = INFINITY;              expect_invalid("infinite scale", p);
        p = good; p.common.bytes_per_block = 0;           expect_invalid("bytes_per_block=0", p);
        p = good; p.common.bytes_per_block += 8;          expect_invalid("bytes_per_block not a multiple of 16", p);
        p = good; p.common.layer_head_stride *= 2;        expect_invalid("layer_head_stride inconsistent with block_size*bpv", p);
        p = good; p.common.num_layers = 0;                expect_invalid("num_layers=0", p);
        p = good; p.num_splits = -5;                      expect_invalid("num_splits<0", p);
        // prefill rejects the same class of mistakes
        int32_t zero = 0;
        int32_t* d_zero; CUDA_OK(cudaMalloc(&d_zero, 4)); CUDA_OK(cudaMemcpy(d_zero, &zero, 4, cudaMemcpyHostToDevice));
        PagedAttentionPrefillChunkParams pf{};
        pf.q = d.q; pf.out = d_out; pf.seq_indices = d_zero; pf.query_abs_pos = d_zero; pf.num_active_queries = 1; pf.common = make_common(w, d);
        ++g_checks;
        if (launch_paged_attention_prefill_chunk(pf, 0) != cudaSuccess) { ++g_failures; std::printf("  FAIL [stress] valid prefill baseline rejected\n"); }
        CUDA_OK(cudaDeviceSynchronize());
        PagedAttentionPrefillChunkParams pbad = pf;
        pbad.common.head_dim = 64;
        ++g_checks;
        if (launch_paged_attention_prefill_chunk(pbad, 0) != cudaErrorInvalidValue) { ++g_failures; std::printf("  FAIL [stress] prefill head_dim=64 not rejected\n"); }
        pbad = pf; pbad.query_abs_pos = nullptr;
        ++g_checks;
        if (launch_paged_attention_prefill_chunk(pbad, 0) != cudaErrorInvalidValue) { ++g_failures; std::printf("  FAIL [stress] prefill query_abs_pos=null not rejected\n"); }
        (void)cudaGetLastError();
        cudaFree(d_zero); cudaFree(d_out); d.release();
        std::printf("  ok   (all rejection checks done; failures, if any, are printed above)\n");
    }

    stress_concurrent_streams();
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        auto next = [&](const char* name) -> const char* {
            if (i + 1 >= argc) { std::printf("missing value for %s\n", name); std::exit(2); }
            return argv[++i];
        };
        if (s == "--cases") a.cases = std::atoi(next("--cases"));
        else if (s == "--seed") a.seed = std::strtoull(next("--seed"), nullptr, 10);
        else if (s == "--max-ctx") a.max_ctx = std::atoi(next("--max-ctx"));
        else if (s == "--only-case") a.only_case = std::atoi(next("--only-case"));
        else if (s == "--soak-seconds") a.soak_seconds = std::atof(next("--soak-seconds"));
        else if (s == "--stress") a.stress = true;
        else if (s == "--verbose") a.verbose = true;
        else { std::printf("unknown argument %s\n", s.c_str()); return 2; }
    }
    int dev = 0;
    CUDA_OK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, dev));
    CUDA_OK(cudaDeviceGetAttribute(&g_optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    g_sm_count = prop.multiProcessorCount;
    std::printf("Device: %s (sm_%d%d), %d SMs, %d KB opt-in shared memory\n", prop.name, prop.major, prop.minor, g_sm_count, g_optin_smem / 1024);

    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };

    if (a.stress) {
        stress_scenarios(a);
    } else {
        long long cases_run = 0, cases_failed = 0;
        uint64_t seed = a.seed;
        bool stop = false;
        while (!stop) {
            std::mt19937_64 master(seed);
            const int n = (a.soak_seconds > 0) ? 50 : a.cases;
            for (int k = 0; k < n && !stop; ++k) {
                std::mt19937_64 rng(master());
                if (a.only_case >= 0 && k != a.only_case) continue;
                Case c;
                if (!gen_case(rng, a.max_ctx, c)) { std::printf("  (case %d: could not generate a case within budget, skipped)\n", k); continue; }
                Args ka = a;
                ka.seed = seed;
                if (a.verbose || a.only_case >= 0) std::printf("  case %d: %s\n", k, c.describe().c_str());
                const long long before = g_failures;
                run_case(c, ka, k);
                ++cases_run;
                if (g_failures != before) ++cases_failed;
                if (g_failures > 25) { std::printf("too many failures, stopping\n"); stop = true; }
                if (a.soak_seconds > 0 && elapsed() >= a.soak_seconds) stop = true;
            }
            if (a.soak_seconds <= 0 || a.only_case >= 0) break;
            ++seed;   // soak: next batch uses fresh seeds
        }
        std::printf("%lld random case(s) run, %lld failed (seed %llu%s, %.1f s)\n", cases_run, cases_failed,
                    static_cast<unsigned long long>(a.seed), a.soak_seconds > 0 ? "+soak" : "", elapsed());
    }

    std::printf("\n%s: %lld checks, %lld failures\n", g_failures == 0 ? "OK" : "FAILED", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
