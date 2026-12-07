// tests/host/test_extreme_boundary_attacks.cpp
//
// Session 3 adversarial pass (see ADVERSARIAL_TESTING_REPORT.md):
// a battery of deliberately wrong/extreme inputs across PagedKVCache's
// and kv_cache_config.hpp's public API, checking that every one is
// rejected with the documented exception/status -- never a crash,
// never silent corruption. Formalized here as a permanent regression
// test (originally run as a standalone /tmp probe) so this exact
// battery is re-verified on every future change, not just once.
#include "hexcore/host/exceptions.hpp"
#include "hexcore/host/kv_cache_config.hpp"
#include "hexcore/host/paged_kv_cache.hpp"

#include <climits>
#include <cstdio>
#include <string>

using namespace hexcore::host;

namespace {
int g_failures = 0;
int g_checks = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}
}  // namespace

int main() {
    KVCacheConfig cfg;
    cfg.head_dim = 128;
    cfg.group_size = 32;
    cfg.num_layers = 2;
    cfg.num_kv_heads = 4;

    // --- num_phys_blocks boundary attacks ---
    try {
        PagedKVCache cache(cfg, 0);
        check(false, "num_phys_blocks=0 should throw");
    } catch (const std::invalid_argument&) { check(true, "num_phys_blocks=0 throws invalid_argument"); }

    try {
        PagedKVCache cache(cfg, INT32_MIN);
        check(false, "num_phys_blocks=INT32_MIN should throw");
    } catch (const std::invalid_argument&) { check(true, "num_phys_blocks=INT32_MIN throws"); }

    try {
        PagedKVCache cache(cfg, -1);
        check(false, "num_phys_blocks=-1 should throw");
    } catch (const std::invalid_argument&) { check(true, "num_phys_blocks=-1 throws"); }

    {
        PagedKVCache cache(cfg, 1);
        cache.begin_sequence(0);
        bool ok = cache.grow_sequence(0, 1);
        check(ok, "num_phys_blocks=1: single-block allocation succeeds");
        check(cache.num_free_blocks() == 0, "num_phys_blocks=1: 0 free after using the only block");
        bool ok2 = cache.grow_sequence(0, cfg.block_size + 1);
        check(!ok2, "num_phys_blocks=1: growing past capacity returns false (OOM), not throw");
    }

    // --- SeqId extreme values ---
    {
        PagedKVCache cache(cfg, 10);
        cache.begin_sequence(-1);
        cache.begin_sequence(INT64_MIN);
        cache.begin_sequence(INT64_MAX);
        check(true, "negative/extreme SeqId values accepted (no documented positivity constraint)");
        try {
            cache.begin_sequence(-1);  // duplicate
            check(false, "duplicate begin_sequence(-1) should throw");
        } catch (const std::invalid_argument&) { check(true, "duplicate SeqId=-1 correctly rejected"); }
    }

    // --- BlockId out-of-range attacks ---
    {
        PagedKVCache cache(cfg, 10);
        try { cache.refcount(-1); check(false, "refcount(-1) should throw"); }
        catch (const HexcoreInvalidBlockException&) { check(true, "refcount(-1) throws HexcoreInvalidBlockException"); }
        try { cache.refcount(1000000); check(false, "refcount(huge) should throw"); }
        catch (const HexcoreInvalidBlockException&) { check(true, "refcount(1000000) throws HexcoreInvalidBlockException"); }

        auto r = cache.try_refcount(-1);
        check(r.status == HexcoreStatus::kInvalidBlockId, "try_refcount(-1) returns kInvalidBlockId status, no throw");

        cache.begin_sequence(0);
        try { cache.share_block(0, -1); check(false, "share_block with block_id=-1 should throw"); }
        catch (const HexcoreInvalidBlockException&) { check(true, "share_block(seq, -1) throws HexcoreInvalidBlockException"); }
        try { cache.share_block(0, INT32_MAX); check(false, "share_block with block_id=INT32_MAX should throw"); }
        catch (const HexcoreInvalidBlockException&) { check(true, "share_block(seq, INT32_MAX) throws HexcoreInvalidBlockException"); }
    }

    // --- Double-free / use-after-free attacks ---
    {
        PagedKVCache cache(cfg, 10);
        cache.begin_sequence(0);
        cache.grow_sequence(0, 1);
        cache.end_sequence(0);
        try { cache.end_sequence(0); check(false, "double end_sequence should throw"); }
        catch (const std::invalid_argument&) { check(true, "double end_sequence(0) correctly rejected"); }
        try { cache.grow_sequence(0, 1); check(false, "grow_sequence on freed seq should throw"); }
        catch (const std::invalid_argument&) { check(true, "grow_sequence on freed sequence correctly rejected"); }
    }

    // --- grow_sequence malformed token counts ---
    {
        PagedKVCache cache(cfg, 10);
        cache.begin_sequence(0);
        try { cache.grow_sequence(0, -5); check(false, "grow_sequence(-5) should throw"); }
        catch (const std::invalid_argument&) { check(true, "grow_sequence(negative) correctly rejected"); }
        bool ok = cache.grow_sequence(0, 0);
        check(ok, "grow_sequence(0) [no growth] succeeds trivially");
    }

    // --- Rapid begin/grow/end churn (10k cycles on a reused SeqId) ---
    {
        PagedKVCache cache(cfg, 10);
        for (int i = 0; i < 10000; ++i) {
            cache.begin_sequence(0);
            cache.grow_sequence(0, 1);
            cache.end_sequence(0);
        }
        check(cache.num_free_blocks() == 10, "10k begin/grow/end cycles: all blocks correctly reclaimed");
    }

    // --- kv_cache_config.hpp arithmetic-overflow-adjacent attacks ---
    try {
        validate_quant_layout(KVPrecision::INT4, 128, 0);
        check(false, "group_size=0 should throw (would divide by zero)");
    } catch (const std::invalid_argument&) { check(true, "group_size=0 correctly rejected before division"); }

    try {
        validate_quant_layout(KVPrecision::INT4, 127, 32);  // not divisible
        check(false, "head_dim=127,group_size=32 (not divisible) should throw");
    } catch (const std::invalid_argument&) { check(true, "non-divisible head_dim/group_size correctly rejected"); }

    try {
        validate_quant_layout(KVPrecision::INT4, -128, 32);
        check(false, "negative head_dim should throw");
    } catch (const std::invalid_argument&) { check(true, "negative head_dim correctly rejected"); }

    {
        KVCacheConfig bad_cfg;
        bad_cfg.head_dim = 128; bad_cfg.group_size = 32; bad_cfg.num_layers = 0; bad_cfg.num_kv_heads = 4;
        try { bad_cfg.validate(); check(false, "num_layers=0 should throw"); }
        catch (const std::invalid_argument&) { check(true, "num_layers=0 correctly rejected"); }

        bad_cfg.num_layers = INT32_MIN;
        try { bad_cfg.validate(); check(false, "num_layers=INT32_MIN should throw"); }
        catch (const std::invalid_argument&) { check(true, "num_layers=INT32_MIN correctly rejected"); }
    }

    {
        // round_up_16 near SIZE_MAX: well-defined unsigned wraparound
        // (not UB), documented as an informational edge case in
        // ADVERSARIAL_TESTING_REPORT.md's Session 3 -- not practically
        // reachable via any real byte-size computation, but verified
        // here to not crash and to be deterministic.
        size_t huge = SIZE_MAX - 5;
        size_t result = round_up_16(huge);
        check(result == 0, "round_up_16(SIZE_MAX-5) wraps to 0 (well-defined unsigned overflow, not UB)");
    }

    if (g_failures == 0) {
        std::printf("OK: %d checks passed\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "FAILED: %d/%d checks failed\n", g_failures, g_checks);
    return 1;
}
