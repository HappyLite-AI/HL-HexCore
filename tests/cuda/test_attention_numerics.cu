// tests/cuda/test_attention_numerics.cu
//
// End-to-end GPU check of the paged attention kernels against an
// INDEPENDENT CPU reference (double precision, written here from the
// layout spec, not by calling the library's device helpers).
//
// What it proves when it passes on a real GPU:
//   1. decode kernel == CPU softmax-attention for FP16 / INT4 / INT2
//      (non-contiguous shuffled physical blocks, GQA, layer offset,
//      permuted seq_indices, lengths that straddle block edges)
//   2. chunked-prefill kernel == CPU causal attention
//   3. hardening guards: -1 block sentinel, over-long token counts, and
//      host-side parameter validation (cudaErrorInvalidValue).
//   4. prints a small timing table (decode at 8k context, batch 1 vs 8)
//      so the "one CTA per (seq, kv_head)" occupancy concern is measured.
//
// Build (Colab / any CUDA machine; T4 = sm_75):
//   nvcc -std=c++17 -O2 -arch=sm_75 -Iinclude \
//        tests/cuda/test_attention_numerics.cu \
//        src/cuda/paged_attention_kernel.cu src/cuda/quant_layout.cu \
//        -L/usr/local/cuda/lib64/stubs -lcuda -o test_attention_numerics && ./test_attention_numerics
// (set HEXCORE_SKIP_BENCH=1 to skip the timing section, e.g. under compute-sanitizer)
//
// Exit code 0 only if every check passed.
#include "hexcore/cuda/paged_attention_kernel.cuh"
#include "hexcore/cuda/quant_layout.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace hexcore::cuda;

static int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                                     \
    do {                                                                     \
        ++g_checks;                                                          \
        if (!(cond)) {                                                       \
            ++g_failures;                                                    \
            std::printf("  FAIL %s:%d  %s  ", __FILE__, __LINE__, #cond);    \
            std::printf(__VA_ARGS__);                                        \
            std::printf("\n");                                               \
        }                                                                    \
    } while (0)
#define CUDA_OK(call)                                                        \
    do {                                                                     \
        cudaError_t e_ = (call);                                             \
        if (e_ != cudaSuccess) {                                             \
            std::printf("CUDA error %s at %s:%d: %s\n", #call, __FILE__,     \
                        __LINE__, cudaGetErrorString(e_));                   \
            std::exit(2);                                                    \
        }                                                                    \
    } while (0)

namespace {

constexpr int kHD = 128;

struct Config {
    int num_layers = 2, layer = 1;
    int num_kv_heads = 2, num_q_heads = 8;  // qhpg = 4
    int block_size = 16;
    int group_size = 32;
    KVPrecision prec = KVPrecision::FP16;
    int num_phys_blocks = 64;
    int max_blocks_per_seq = 7;
    size_t bpv() const { return bytes_per_token_vector(prec, kHD, group_size); }
    size_t stride() const { return static_cast<size_t>(block_size) * bpv(); }
    size_t bytes_per_block() const {
        return static_cast<size_t>(num_layers) * num_kv_heads * 2 * stride();
    }
    int qhpg() const { return num_q_heads / num_kv_heads; }
};

// ---- independent CPU decode of one packed vector (from the layout spec) ----
static void cpu_unpack(const Config& c, const uint8_t* vec, float* out) {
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
        const int g = i / c.group_size;
        out[i] = static_cast<float>(code) * meta[2 * g] + meta[2 * g + 1];
    }
}

struct World {
    Config c;
    int num_seqs = 0;
    std::vector<int> lens;                     // logical token counts
    std::vector<int32_t> block_ids;            // [num_seqs, max_blocks]
    std::vector<uint8_t> arena;                // host image
    // dequantised ground truth the kernel must reproduce:
    // kv[(seq*H + head)*2 + isV][token][128]
    std::vector<std::vector<float>> kv;
    std::vector<float> q;                      // [num_seqs, num_q_heads, 128]
};

static size_t plane_off(const Config& c, int kv_head, bool is_v) {
    return kv_slice_offset(c.layer, kv_head, is_v, 0, c.num_kv_heads, c.stride(), c.bpv());
}

static World build_world(const Config& c, const std::vector<int>& lens, uint32_t seed) {
    World w;
    w.c = c;
    w.num_seqs = static_cast<int>(lens.size());
    w.lens = lens;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);

    // shuffled, non-contiguous physical blocks
    std::vector<int32_t> perm(c.num_phys_blocks);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    w.block_ids.assign(static_cast<size_t>(w.num_seqs) * c.max_blocks_per_seq, -1);
    size_t next = 0;
    for (int s = 0; s < w.num_seqs; ++s)
        for (int lb = 0; lb < c.max_blocks_per_seq; ++lb)
            w.block_ids[static_cast<size_t>(s) * c.max_blocks_per_seq + lb] = perm[next++];

    w.arena.assign(static_cast<size_t>(c.num_phys_blocks) * c.bytes_per_block(), 0xA5);  // poison

    // Generate FP32 data for EVERY addressable token (so clamp tests have data).
    const int total_tokens = c.max_blocks_per_seq * c.block_size;
    const size_t nvec = static_cast<size_t>(total_tokens);
    w.kv.assign(static_cast<size_t>(w.num_seqs) * c.num_kv_heads * 2, {});

    // device staging for quantisation
    __half* d_src = nullptr;
    uint8_t* d_dst = nullptr;
    CUDA_OK(cudaMalloc(&d_src, nvec * kHD * sizeof(__half)));
    CUDA_OK(cudaMalloc(&d_dst, nvec * c.bpv()));

    for (int s = 0; s < w.num_seqs; ++s) {
        for (int h = 0; h < c.num_kv_heads; ++h) {
            for (int isv = 0; isv < 2; ++isv) {
                std::vector<__half> src(nvec * kHD);
                for (auto& x : src) x = __float2half(nd(rng));
                std::vector<uint8_t> packed(nvec * c.bpv());
                if (c.prec == KVPrecision::FP16) {
                    std::memcpy(packed.data(), src.data(), packed.size());
                } else {
                    CUDA_OK(cudaMemcpy(d_src, src.data(), src.size() * sizeof(__half), cudaMemcpyHostToDevice));
                    CUDA_OK(launch_quantize_kv(d_src, d_dst, c.bpv(), static_cast<int>(nvec), kHD,
                                               c.group_size, c.prec, 0));
                    CUDA_OK(cudaDeviceSynchronize());
                    CUDA_OK(cudaMemcpy(packed.data(), d_dst, packed.size(), cudaMemcpyDeviceToHost));
                }
                auto& truth = w.kv[(static_cast<size_t>(s) * c.num_kv_heads + h) * 2 + isv];
                truth.assign(nvec * kHD, 0.f);
                for (int t = 0; t < total_tokens; ++t) {
                    const uint8_t* vec = packed.data() + static_cast<size_t>(t) * c.bpv();
                    cpu_unpack(c, vec, truth.data() + static_cast<size_t>(t) * kHD);
                    const int lb = t / c.block_size, tib = t % c.block_size;
                    const int32_t pb = w.block_ids[static_cast<size_t>(s) * c.max_blocks_per_seq + lb];
                    uint8_t* dst = w.arena.data() + static_cast<size_t>(pb) * c.bytes_per_block() +
                                   plane_off(c, h, isv) + static_cast<size_t>(tib) * c.bpv();
                    std::memcpy(dst, vec, c.bpv());
                }
            }
        }
    }
    CUDA_OK(cudaFree(d_src));
    CUDA_OK(cudaFree(d_dst));

    w.q.resize(static_cast<size_t>(w.num_seqs) * c.num_q_heads * kHD);
    for (auto& x : w.q) x = __half2float(__float2half(nd(rng)));
    return w;
}

// CPU reference (double) for one (row q, seq, q_head) over `len` tokens.
static void cpu_attention(const World& w, const float* qvec, int seq, int q_head, int len, float* out) {
    const Config& c = w.c;
    const int kvh = q_head / c.qhpg();
    const auto& K = w.kv[(static_cast<size_t>(seq) * c.num_kv_heads + kvh) * 2 + 0];
    const auto& V = w.kv[(static_cast<size_t>(seq) * c.num_kv_heads + kvh) * 2 + 1];
    const double scale = 1.0 / std::sqrt(static_cast<double>(kHD));
    if (len <= 0) { for (int i = 0; i < kHD; ++i) out[i] = 0.f; return; }
    std::vector<double> sc(len);
    double mx = -1e300;
    for (int t = 0; t < len; ++t) {
        double d = 0;
        for (int i = 0; i < kHD; ++i) d += static_cast<double>(qvec[i]) * K[static_cast<size_t>(t) * kHD + i];
        sc[t] = d * scale;
        mx = std::max(mx, sc[t]);
    }
    double sum = 0;
    for (int t = 0; t < len; ++t) { sc[t] = std::exp(sc[t] - mx); sum += sc[t]; }
    for (int i = 0; i < kHD; ++i) {
        double a = 0;
        for (int t = 0; t < len; ++t) a += sc[t] * V[static_cast<size_t>(t) * kHD + i];
        out[i] = static_cast<float>(a / sum);
    }
}

struct DevWorld {
    uint8_t* arena = nullptr;
    int32_t* table = nullptr;
    int32_t* ntok = nullptr;
    __half* q = nullptr;
    __half* out = nullptr;
    int32_t* seq_idx = nullptr;
};

static PagedAttentionCommonParams make_common(const World& w, const DevWorld& d) {
    PagedAttentionCommonParams p{};
    const Config& c = w.c;
    p.kv_arena_base = d.arena;
    p.block_table.block_ids = d.table;
    p.block_table.seq_num_tokens = d.ntok;
    p.block_table.max_logical_blocks_per_seq = c.max_blocks_per_seq;
    p.bytes_per_block = c.bytes_per_block();
    p.layer_head_stride = c.stride();
    p.layer = c.layer;
    p.num_layers = c.num_layers;
    p.num_kv_heads = c.num_kv_heads;
    p.num_q_heads = c.num_q_heads;
    p.head_dim = kHD;
    p.block_size = c.block_size;
    p.quant_group_size = c.group_size;
    p.precision = c.prec;
    p.scale = 1.0f / std::sqrt(static_cast<float>(kHD));
    p.kv_arena_tensor_map = nullptr;
    return p;
}

static DevWorld upload(const World& w, const std::vector<int32_t>& table, const std::vector<int32_t>& ntok) {
    DevWorld d;
    const size_t qn = w.q.size();
    CUDA_OK(cudaMalloc(&d.arena, w.arena.size()));
    CUDA_OK(cudaMemcpy(d.arena, w.arena.data(), w.arena.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMalloc(&d.table, table.size() * 4));
    CUDA_OK(cudaMemcpy(d.table, table.data(), table.size() * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMalloc(&d.ntok, ntok.size() * 4));
    CUDA_OK(cudaMemcpy(d.ntok, ntok.data(), ntok.size() * 4, cudaMemcpyHostToDevice));
    std::vector<__half> qh(qn);
    for (size_t i = 0; i < qn; ++i) qh[i] = __float2half(w.q[i]);
    CUDA_OK(cudaMalloc(&d.q, qn * 2));
    CUDA_OK(cudaMemcpy(d.q, qh.data(), qn * 2, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMalloc(&d.out, qn * 2));
    CUDA_OK(cudaMemset(d.out, 0xFF, qn * 2));  // NaN poison: untouched output is detected
    return d;
}
static void release(DevWorld& d) {
    cudaFree(d.arena); cudaFree(d.table); cudaFree(d.ntok); cudaFree(d.q); cudaFree(d.out); cudaFree(d.seq_idx);
}

static const char* pname(KVPrecision p) {
    return p == KVPrecision::FP16 ? "FP16" : p == KVPrecision::INT4 ? "INT4" : "INT2";
}

// Compares kernel output rows against CPU reference with per-row expected lengths.
static double compare_rows(const World& w, const std::vector<__half>& got, const std::vector<int>& row_seq,
                           const std::vector<int>& row_len, const std::vector<int>& row_qslot) {
    double worst = 0;
    const Config& c = w.c;
    std::vector<float> ref(kHD);
    for (size_t r = 0; r < row_seq.size(); ++r) {
        for (int qh = 0; qh < c.num_q_heads; ++qh) {
            const float* qv = w.q.data() + (static_cast<size_t>(row_qslot[r]) * c.num_q_heads + qh) * kHD;
            cpu_attention(w, qv, row_seq[r], qh, row_len[r], ref.data());
            for (int i = 0; i < kHD; ++i) {
                const float g = __half2float(got[(r * c.num_q_heads + qh) * kHD + i]);
                const double err = std::isfinite(g) ? std::fabs(g - ref[i]) : 1e9;
                worst = std::max(worst, err);
            }
        }
    }
    return worst;
}

static void test_decode_and_prefill(KVPrecision prec) {
    Config c;
    c.prec = prec;
    const std::vector<int> lens = {1, 15, 16, 17, 100};
    World w = build_world(c, lens, 1234u + static_cast<uint32_t>(prec));
    const int S = w.num_seqs;
    std::vector<int32_t> ntok(lens.begin(), lens.end());
    DevWorld d = upload(w, w.block_ids, ntok);
    // permuted indirection: kernel row i handles sequence perm[i]; q/out are indexed by seq_idx
    std::vector<int32_t> order = {3, 0, 4, 2, 1};
    CUDA_OK(cudaMalloc(&d.seq_idx, order.size() * 4));
    CUDA_OK(cudaMemcpy(d.seq_idx, order.data(), order.size() * 4, cudaMemcpyHostToDevice));

    PagedAttentionDecodeParams dp{};
    dp.q = d.q; dp.out = d.out; dp.seq_indices = d.seq_idx; dp.num_active_seqs = S;
    dp.common = make_common(w, d);
    CUDA_OK(launch_paged_attention_decode(dp, 0));
    CUDA_OK(cudaDeviceSynchronize());
    std::vector<__half> got(w.q.size());
    CUDA_OK(cudaMemcpy(got.data(), d.out, got.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<int> rs(S), rl(S), rq(S);
    for (int s = 0; s < S; ++s) { rs[s] = s; rl[s] = lens[s]; rq[s] = s; }
    const double e = compare_rows(w, got, rs, rl, rq);
    std::printf("  decode  %-4s max|err| = %.3e\n", pname(prec), e);
    CHECK(e < 2e-2, "decode %s error %.3e", pname(prec), e);

    // ---- split-K decode (flash-decoding): must equal the CPU reference for every split count ----
    {
        float* ws = nullptr;
        const size_t ws_bytes = paged_attention_decode_workspace_bytes(S, c.num_q_heads, kHD, kMaxDecodeSplits);
        CUDA_OK(cudaMalloc(&ws, ws_bytes));
        for (int req : {2, 3, 5, 8, 64}) {
            PagedAttentionDecodeParams sp = dp;
            sp.split_workspace = ws; sp.split_workspace_bytes = ws_bytes; sp.num_splits = req;
            const int eff = paged_attention_decode_effective_splits(sp);
            const int expect = std::min(req, c.max_blocks_per_seq);   // table width = 7 blocks
            CHECK(eff == expect, "effective splits %d != expected %d (requested %d)", eff, expect, req);
            CUDA_OK(cudaMemset(d.out, 0xFF, got.size() * 2));
            CUDA_OK(launch_paged_attention_decode(sp, 0));
            CUDA_OK(cudaDeviceSynchronize());
            CUDA_OK(cudaMemcpy(got.data(), d.out, got.size() * 2, cudaMemcpyDeviceToHost));
            const double es = compare_rows(w, got, rs, rl, rq);
            std::printf("  split-K %-4s requested=%-2d effective=%-2d max|err| = %.3e\n", pname(prec), req, eff, es);
            CHECK(es < 2e-2, "split-K %s S=%d error %.3e", pname(prec), req, es);
        }
        // explicit "force single CTA" and "workspace too small" both fall back to the legacy path
        PagedAttentionDecodeParams one = dp; one.split_workspace = ws; one.split_workspace_bytes = ws_bytes; one.num_splits = 1;
        CHECK(paged_attention_decode_effective_splits(one) == 1, "num_splits=1 must force the single-CTA path");
        PagedAttentionDecodeParams tiny = one; tiny.num_splits = 8;
        tiny.split_workspace_bytes = paged_attention_decode_workspace_bytes(S, c.num_q_heads, kHD, 1);
        CHECK(paged_attention_decode_effective_splits(tiny) == 1, "workspace for 1 split must fall back to 1");
        CUDA_OK(cudaFree(ws));
    }

    // ---- chunked prefill: rows = (seq, abs_pos) ----
    struct Row { int seq, pos; };
    const std::vector<Row> rows = {{0, 0}, {3, 16}, {4, 99}, {2, 15}, {1, 7}};
    const int R = static_cast<int>(rows.size());
    std::vector<int32_t> pseq, ppos;
    for (auto& r : rows) { pseq.push_back(r.seq); ppos.push_back(r.pos); }
    int32_t *d_pseq, *d_ppos;
    __half *d_pq, *d_pout;
    CUDA_OK(cudaMalloc(&d_pseq, R * 4)); CUDA_OK(cudaMalloc(&d_ppos, R * 4));
    CUDA_OK(cudaMemcpy(d_pseq, pseq.data(), R * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_ppos, ppos.data(), R * 4, cudaMemcpyHostToDevice));
    const size_t pqn = static_cast<size_t>(R) * c.num_q_heads * kHD;
    std::vector<__half> pq(pqn);
    World wq = w;  // prefill rows reuse the first R q rows
    for (size_t i = 0; i < pqn; ++i) pq[i] = __float2half(w.q[i]);
    CUDA_OK(cudaMalloc(&d_pq, pqn * 2)); CUDA_OK(cudaMalloc(&d_pout, pqn * 2));
    CUDA_OK(cudaMemcpy(d_pq, pq.data(), pqn * 2, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemset(d_pout, 0xFF, pqn * 2));
    PagedAttentionPrefillChunkParams pp{};
    pp.q = d_pq; pp.out = d_pout; pp.seq_indices = d_pseq; pp.query_abs_pos = d_ppos;
    pp.num_active_queries = R; pp.common = make_common(w, d);
    CUDA_OK(launch_paged_attention_prefill_chunk(pp, 0));
    CUDA_OK(cudaDeviceSynchronize());
    std::vector<__half> pgot(pqn);
    CUDA_OK(cudaMemcpy(pgot.data(), d_pout, pqn * 2, cudaMemcpyDeviceToHost));
    std::vector<int> prs, prl, prq;
    for (int i = 0; i < R; ++i) { prs.push_back(rows[i].seq); prl.push_back(rows[i].pos + 1); prq.push_back(i); }
    const double pe = compare_rows(w, pgot, prs, prl, prq);
    std::printf("  prefill %-4s max|err| = %.3e\n", pname(prec), pe);
    CHECK(pe < 2e-2, "prefill %s error %.3e", pname(prec), pe);
    cudaFree(d_pseq); cudaFree(d_ppos); cudaFree(d_pq); cudaFree(d_pout);

    if (prec == KVPrecision::FP16) {
        // ---- guard G1: -1 sentinel at logical block 3 of seq 4 (len 100): attend only 48 tokens
        std::vector<int32_t> t1 = w.block_ids;
        t1[static_cast<size_t>(4) * c.max_blocks_per_seq + 3] = -1;
        CUDA_OK(cudaMemcpy(d.table, t1.data(), t1.size() * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemset(d.out, 0xFF, got.size() * 2));
        CUDA_OK(launch_paged_attention_decode(dp, 0));
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(got.data(), d.out, got.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<int> s1 = {4}, l1 = {48}, q1 = {4};
        std::vector<__half> only4;
        for (int qh = 0; qh < c.num_q_heads; ++qh)
            for (int i = 0; i < kHD; ++i) only4.push_back(got[(static_cast<size_t>(4) * c.num_q_heads + qh) * kHD + i]);
        const double g1 = compare_rows(w, only4, s1, l1, q1);
        std::printf("  guard   -1 block sentinel: max|err| vs 48-token truncation = %.3e\n", g1);
        CHECK(g1 < 2e-2, "sentinel truncation error %.3e", g1);

        // ---- guard G3: first block -1 -> zeros
        std::vector<int32_t> t3 = w.block_ids;
        t3[static_cast<size_t>(2) * c.max_blocks_per_seq + 0] = -1;
        CUDA_OK(cudaMemcpy(d.table, t3.data(), t3.size() * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemset(d.out, 0xFF, got.size() * 2));
        CUDA_OK(launch_paged_attention_decode(dp, 0));
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(got.data(), d.out, got.size() * 2, cudaMemcpyDeviceToHost));
        bool zeros = true;
        for (int qh = 0; qh < c.num_q_heads; ++qh)
            for (int i = 0; i < kHD; ++i)
                zeros &= (__half2float(got[(static_cast<size_t>(2) * c.num_q_heads + qh) * kHD + i]) == 0.f);
        std::printf("  guard   first block -1 -> zero output: %s\n", zeros ? "yes" : "NO");
        CHECK(zeros, "first-block sentinel must yield zeros");

        // ---- guard G2: absurd token count is clamped to the table width (7*16 = 112)
        CUDA_OK(cudaMemcpy(d.table, w.block_ids.data(), w.block_ids.size() * 4, cudaMemcpyHostToDevice));
        std::vector<int32_t> huge(S, 100000);
        CUDA_OK(cudaMemcpy(d.ntok, huge.data(), huge.size() * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemset(d.out, 0xFF, got.size() * 2));
        CUDA_OK(launch_paged_attention_decode(dp, 0));
        CUDA_OK(cudaDeviceSynchronize());  // must not fault
        CUDA_OK(cudaMemcpy(got.data(), d.out, got.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<int> rl2(S, c.max_blocks_per_seq * c.block_size);
        const double g2 = compare_rows(w, got, rs, rl2, rq);
        std::printf("  guard   over-long token count clamped to 112: max|err| = %.3e\n", g2);
        CHECK(g2 < 2e-2, "clamp error %.3e", g2);

        // ---- guard G4: host-side validation rejects inconsistent params
        auto expect_invalid = [&](const char* what, PagedAttentionDecodeParams bad) {
            const cudaError_t r = launch_paged_attention_decode(bad, 0);
            CUDA_OK(cudaGetLastError() == cudaSuccess ? cudaSuccess : cudaSuccess);  // clear sticky state (none expected)
            CHECK(r == cudaErrorInvalidValue, "%s: got %s", what, cudaGetErrorString(r));
        };
        PagedAttentionDecodeParams b;
        b = dp; b.common.block_size = 0;                    expect_invalid("block_size=0", b);
        b = dp; b.common.layer = c.num_layers;              expect_invalid("layer out of range", b);
        b = dp; b.common.layer = -1;                        expect_invalid("negative layer", b);
        b = dp; b.common.layer_head_stride += 16;           expect_invalid("stride mismatch", b);
        b = dp; b.common.bytes_per_block -= 16;             expect_invalid("bytes_per_block too small", b);
        b = dp; b.common.scale = 0.f;                       expect_invalid("scale=0", b);
        b = dp; b.common.scale = NAN;                       expect_invalid("scale=NaN", b);
        b = dp; b.q = nullptr;                              expect_invalid("q=null", b);
        b = dp; b.common.kv_arena_base = nullptr;           expect_invalid("arena=null", b);
        b = dp; b.common.block_table.max_logical_blocks_per_seq = 0; expect_invalid("max_blocks=0", b);
        b = dp; b.common.block_size = 1 << 20;              expect_invalid("huge block_size", b);
        // sanity: unmodified params are still accepted after all the rejections
        CUDA_OK(cudaMemcpy(d.ntok, ntok.data(), ntok.size() * 4, cudaMemcpyHostToDevice));
        CHECK(launch_paged_attention_decode(dp, 0) == cudaSuccess, "valid params still accepted");
        CUDA_OK(cudaDeviceSynchronize());

        // ---- split-path guards ----
        float* ws = nullptr;
        const size_t ws_bytes = paged_attention_decode_workspace_bytes(S, c.num_q_heads, kHD, kMaxDecodeSplits);
        CUDA_OK(cudaMalloc(&ws, ws_bytes + 16));
        PagedAttentionDecodeParams sp = dp;
        sp.split_workspace = ws; sp.split_workspace_bytes = ws_bytes; sp.num_splits = 4;
        // (a) over-long token count, split path: clamped to the table width (112), all blocks valid
        CUDA_OK(cudaMemcpy(d.ntok, huge.data(), huge.size() * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemset(d.out, 0xFF, got.size() * 2));
        CUDA_OK(launch_paged_attention_decode(sp, 0));
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(got.data(), d.out, got.size() * 2, cudaMemcpyDeviceToHost));
        const double sg2 = compare_rows(w, got, rs, rl2, rq);
        std::printf("  guard   split path, over-long token count: max|err| = %.3e\n", sg2);
        CHECK(sg2 < 2e-2, "split clamp error %.3e", sg2);
        // (b) -1 sentinels in the split path: no fault (memcheck verifies), all outputs finite
        std::vector<int32_t> t5 = w.block_ids;
        t5[static_cast<size_t>(4) * c.max_blocks_per_seq + 3] = -1;   // hole inside seq 4
        t5[static_cast<size_t>(2) * c.max_blocks_per_seq + 0] = -1;   // seq 2 starts with an unallocated block
        t5[static_cast<size_t>(0) * c.max_blocks_per_seq + 0] = -1;   // seq 0 (1 token): its only block missing
        CUDA_OK(cudaMemcpy(d.table, t5.data(), t5.size() * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d.ntok, ntok.data(), ntok.size() * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemset(d.out, 0xFF, got.size() * 2));
        CUDA_OK(launch_paged_attention_decode(sp, 0));
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(got.data(), d.out, got.size() * 2, cudaMemcpyDeviceToHost));
        bool all_finite = true;
        for (const __half& hv : got) all_finite &= std::isfinite(__half2float(hv));
        std::printf("  guard   split path with -1 block ids: outputs finite = %s\n", all_finite ? "yes" : "NO");
        CHECK(all_finite, "split path with sentinels must still produce finite output");
        CUDA_OK(cudaMemcpy(d.table, w.block_ids.data(), w.block_ids.size() * 4, cudaMemcpyHostToDevice));
        // (c) invalid split parameters are rejected up front
        PagedAttentionDecodeParams bs = sp; bs.num_splits = -1;
        CHECK(launch_paged_attention_decode(bs, 0) == cudaErrorInvalidValue, "negative num_splits must be rejected");
        bs = sp; bs.split_workspace = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(ws) + 1);
        CHECK(launch_paged_attention_decode(bs, 0) == cudaErrorInvalidValue, "misaligned workspace must be rejected");
        CUDA_OK(cudaFree(ws));
    }
    release(d);
}

// Long-context correctness: the short tests above never need more than 7 blocks, so the
// split counts the AUTO heuristic really picks on long sequences (e.g. S=20 at 8k tokens) were
// only benchmarked, never checked against a reference. This closes that gap.
static void test_long_context(KVPrecision prec) {
    Config c;
    c.prec = prec; c.num_layers = 1; c.layer = 0; c.num_kv_heads = 2; c.num_q_heads = 8;
    // HEXCORE_SHORT_LONG_CTX=1 (set by tools/full_check.py for compute-sanitizer runs, which are
    // ~100x slower) shrinks the table to 1024 tokens; splits > 7 are still exercised.
    const bool shrink = std::getenv("HEXCORE_SHORT_LONG_CTX") != nullptr;
    c.block_size = 16; c.max_blocks_per_seq = shrink ? 64 : 512;      // table width in blocks
    const std::vector<int> lens = shrink ? std::vector<int>{1024, 513, 33}   // full, odd, short (most splits empty)
                                         : std::vector<int>{8192, 4097, 33};
    c.num_phys_blocks = static_cast<int>(lens.size()) * c.max_blocks_per_seq;
    World w = build_world(c, lens, 777u + static_cast<uint32_t>(prec));
    const int S = w.num_seqs;
    std::vector<int32_t> ntok(lens.begin(), lens.end());
    DevWorld d = upload(w, w.block_ids, ntok);
    std::vector<int32_t> order = {0, 1, 2};
    CUDA_OK(cudaMalloc(&d.seq_idx, order.size() * 4));
    CUDA_OK(cudaMemcpy(d.seq_idx, order.data(), order.size() * 4, cudaMemcpyHostToDevice));
    PagedAttentionDecodeParams dp{};
    dp.q = d.q; dp.out = d.out; dp.seq_indices = d.seq_idx; dp.num_active_seqs = S;
    dp.common = make_common(w, d);
    std::vector<int> rs = {0, 1, 2}, rl(lens.begin(), lens.end()), rq = {0, 1, 2};
    std::vector<__half> got(w.q.size());

    float* ws = nullptr;
    const size_t ws_bytes = paged_attention_decode_workspace_bytes(S, c.num_q_heads, kHD, kMaxDecodeSplits);
    CUDA_OK(cudaMalloc(&ws, ws_bytes));
    for (int req : {1, 0, 20, 64, 128}) {   // 1 = legacy single-CTA, 0 = auto
        PagedAttentionDecodeParams sp = dp;
        if (req != 1) { sp.split_workspace = ws; sp.split_workspace_bytes = ws_bytes; }
        sp.num_splits = req;
        const int eff = paged_attention_decode_effective_splits(sp);
        CUDA_OK(cudaMemset(d.out, 0xFF, got.size() * 2));
        CUDA_OK(launch_paged_attention_decode(sp, 0));
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(got.data(), d.out, got.size() * 2, cudaMemcpyDeviceToHost));
        const double e = compare_rows(w, got, rs, rl, rq);
        std::printf("  long-ctx %-4s lens={%d,%d,%d} requested=%-3d effective=%-3d max|err| = %.3e\n",
                    pname(prec), lens[0], lens[1], lens[2], req, eff, e);
        CHECK(e < 2e-2, "long-context %s requested=%d effective=%d error %.3e", pname(prec), req, eff, e);
        if (req >= 20) CHECK(eff >= 2, "long context must actually take the split path (effective=%d)", eff);
    }
    CUDA_OK(cudaFree(ws));
    release(d);
}

static void bench_decode() {
    // Measures the occupancy concern: grid = (batch, kv_heads), each CTA walks the whole context.
    Config c;
    c.num_layers = 1; c.layer = 0; c.num_kv_heads = 8; c.num_q_heads = 32;
    c.block_size = 16; c.prec = KVPrecision::FP16;
    const int len = 8192;
    c.max_blocks_per_seq = len / c.block_size;
    for (int batch : {1, 8, 32}) {
        c.num_phys_blocks = batch * c.max_blocks_per_seq;
        const size_t arena_bytes = static_cast<size_t>(c.num_phys_blocks) * c.bytes_per_block();
        uint8_t* arena; CUDA_OK(cudaMalloc(&arena, arena_bytes)); CUDA_OK(cudaMemset(arena, 0, arena_bytes));
        std::vector<int32_t> table(static_cast<size_t>(batch) * c.max_blocks_per_seq);
        std::iota(table.begin(), table.end(), 0);
        std::vector<int32_t> ntok(batch, len), order(batch);
        std::iota(order.begin(), order.end(), 0);
        int32_t *d_t, *d_n, *d_o; __half *d_q, *d_out;
        CUDA_OK(cudaMalloc(&d_t, table.size() * 4)); CUDA_OK(cudaMemcpy(d_t, table.data(), table.size() * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMalloc(&d_n, batch * 4)); CUDA_OK(cudaMemcpy(d_n, ntok.data(), batch * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMalloc(&d_o, batch * 4)); CUDA_OK(cudaMemcpy(d_o, order.data(), batch * 4, cudaMemcpyHostToDevice));
        const size_t qn = static_cast<size_t>(batch) * c.num_q_heads * kHD;
        CUDA_OK(cudaMalloc(&d_q, qn * 2)); CUDA_OK(cudaMemset(d_q, 0, qn * 2));
        CUDA_OK(cudaMalloc(&d_out, qn * 2));
        World w; w.c = c;
        DevWorld d; d.arena = arena; d.table = d_t; d.ntok = d_n;
        PagedAttentionDecodeParams p{};
        p.q = d_q; p.out = d_out; p.seq_indices = d_o; p.num_active_seqs = batch; p.common = make_common(w, d);
        CUDA_OK(launch_paged_attention_decode(p, 0));  // warm-up
        CUDA_OK(cudaDeviceSynchronize());
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        const int iters = 20;
        cudaEventRecord(a);
        for (int i = 0; i < iters; ++i) CUDA_OK(launch_paged_attention_decode(p, 0));
        cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b);
        const double bytes = static_cast<double>(batch) * c.num_kv_heads * len * 2 * 256.0;  // K+V fp16 per token per head
        const double us = ms * 1000.0 / iters;
        std::printf("  bench   batch=%d ctx=%d kv_heads=%d  single-CTA: %.1f us/launch, %.1f GB/s effective KV read\n",
                    batch, len, c.num_kv_heads, us, bytes / (us * 1e-6) / 1e9);
        {   // same launch with split-K workspace, auto split count
            float* ws = nullptr;
            const size_t ws_bytes = paged_attention_decode_workspace_bytes(batch, c.num_q_heads, kHD, kMaxDecodeSplits);
            CUDA_OK(cudaMalloc(&ws, ws_bytes));
            PagedAttentionDecodeParams sp = p;
            sp.split_workspace = ws; sp.split_workspace_bytes = ws_bytes; sp.num_splits = 0;
            const int eff = paged_attention_decode_effective_splits(sp);
            CUDA_OK(launch_paged_attention_decode(sp, 0));  // warm-up
            CUDA_OK(cudaDeviceSynchronize());
            cudaEventRecord(a);
            for (int i = 0; i < iters; ++i) CUDA_OK(launch_paged_attention_decode(sp, 0));
            cudaEventRecord(b); cudaEventSynchronize(b);
            float ms2; cudaEventElapsedTime(&ms2, a, b);
            const double us2 = ms2 * 1000.0 / iters;
            std::printf("  bench   batch=%d ctx=%d kv_heads=%d  split-K (auto, S=%d): %.1f us/launch, %.1f GB/s  => %.1fx faster\n",
                        batch, len, c.num_kv_heads, eff, us2, bytes / (us2 * 1e-6) / 1e9, us / us2);
            cudaFree(ws);
        }
        cudaFree(arena); cudaFree(d_t); cudaFree(d_n); cudaFree(d_o); cudaFree(d_q); cudaFree(d_out);
    }
    std::printf("  (T4 peak DRAM bandwidth is ~320 GB/s. Timings come from ONE process with %d iterations each and\n"
                "   vary noticeably between runs on shared GPUs: re-run before drawing conclusions from small differences.)\n", 20);
}

}  // namespace

int main() {
    int dev = 0;
    CUDA_OK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, dev));
    std::printf("Device: %s (sm_%d%d), %d SMs\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    for (KVPrecision p : {KVPrecision::FP16, KVPrecision::INT4, KVPrecision::INT2}) {
        std::printf("[%s]\n", pname(p));
        test_decode_and_prefill(p);
    }
    std::printf("[long-context]\n");
    for (KVPrecision p : {KVPrecision::FP16, KVPrecision::INT4, KVPrecision::INT2}) test_long_context(p);
    if (std::getenv("HEXCORE_SKIP_BENCH") == nullptr) {
        std::printf("[bench]\n");
        bench_decode();
    } else {
        std::printf("[bench] skipped (HEXCORE_SKIP_BENCH set)\n");
    }

    std::printf("\n%s: %d checks, %d failures\n", g_failures == 0 ? "OK" : "FAILED", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
