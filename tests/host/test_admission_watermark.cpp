// tests/host/test_admission_watermark.cpp
//
// Tests hexcore::host::PagedKVCache::has_admission_headroom() and
// KVCacheConfig::admission_watermark_fraction -- the advisory
// admission-control signal for a scheduler deciding whether to admit
// a brand-new sequence. Covers: disabled-by-default behavior,
// crossing the watermark threshold as capacity is consumed, config
// validation of the fraction's valid range, and interaction with LRU
// eviction (evictable-pool blocks count as free capacity).
#include "hexcore/host/kv_cache_config.hpp"
#include "hexcore/host/paged_kv_cache.hpp"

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

KVCacheConfig make_config(double watermark = 0.0) {
    KVCacheConfig cfg;
    cfg.head_dim = 128;
    cfg.group_size = 32;
    cfg.num_layers = 2;
    cfg.num_kv_heads = 4;
    cfg.admission_watermark_fraction = watermark;
    return cfg;
}
}  // namespace

int main() {
    // --- Disabled by default: always reports headroom, even at 0 free blocks. ---
    {
        KVCacheConfig cfg = make_config();  // watermark 0.0 = disabled
        check(cfg.admission_watermark_fraction == 0.0, "admission_watermark_fraction defaults to 0.0 (disabled)");

        PagedKVCache cache(cfg, 2);
        check(cache.has_admission_headroom(), "headroom reported with full capacity, watermark disabled");
        cache.begin_sequence(0);
        cache.grow_sequence(0, KVCacheConfig{}.block_size * 2);  // consume ALL capacity
        check(cache.num_free_blocks() == 0, "capacity fully consumed");
        check(cache.has_admission_headroom(),
              "watermark disabled: STILL reports headroom even at 0 free blocks -- matches pre-existing "
              "behavior (no admission gating unless explicitly configured)");
    }

    // --- Enabled: crosses from true to false as capacity is consumed. ---
    {
        PagedKVCache cache(make_config(/*watermark=*/0.25), 8);  // reserve 25% = 2 of 8 blocks
        const int32_t bs = KVCacheConfig{}.block_size;

        check(cache.has_admission_headroom(), "headroom available at full capacity (8/8 free, well above 25%)");

        cache.begin_sequence(0);
        cache.grow_sequence(0, bs * 5);  // consume 5 -> 3 free (37.5%, still above 25%)
        check(cache.num_free_blocks() == 3, "3 blocks free after consuming 5 of 8");
        check(cache.has_admission_headroom(), "37.5% free is still above the 25% watermark");

        cache.begin_sequence(1);
        cache.grow_sequence(1, bs);  // consume 1 more -> 2 free (25%, at the threshold, not above it)
        check(cache.num_free_blocks() == 2, "2 blocks free after consuming 6 of 8");
        check(!cache.has_admission_headroom(),
              "25% free is AT the watermark, not above it -- has_admission_headroom() correctly returns false "
              "(strict '>' comparison, matching the doc comment: 'to or below' triggers false)");
    }

    // --- Config validation: fraction must be in [0.0, 1.0). ---
    {
        KVCacheConfig cfg = make_config(1.0);  // exactly 1.0 -- invalid (would mean "never admit")
        try {
            cfg.validate();
            check(false, "admission_watermark_fraction=1.0 should be rejected by validate()");
        } catch (const std::invalid_argument&) {
            check(true, "admission_watermark_fraction=1.0 correctly rejected (would mean 'never admit new work')");
        }

        KVCacheConfig cfg2 = make_config(-0.1);
        try {
            cfg2.validate();
            check(false, "negative admission_watermark_fraction should be rejected by validate()");
        } catch (const std::invalid_argument&) {
            check(true, "negative admission_watermark_fraction correctly rejected");
        }

        KVCacheConfig cfg3 = make_config(5.0);  // the "5% vs 5.0" mixup the error message warns about
        try {
            cfg3.validate();
            check(false, "admission_watermark_fraction=5.0 (percentage/fraction mixup) should be rejected");
        } catch (const std::invalid_argument&) {
            check(true, "admission_watermark_fraction=5.0 correctly rejected as out of [0.0, 1.0) range");
        }

        KVCacheConfig cfg4 = make_config(0.99);  // valid, just extreme
        cfg4.validate();  // must not throw
        check(true, "admission_watermark_fraction=0.99 (extreme but valid) is accepted");
    }

    // --- Advisory only: does NOT block grow_sequence() on an existing sequence. ---
    {
        PagedKVCache cache(make_config(/*watermark=*/0.5), 4);  // aggressive 50% reserve
        cache.begin_sequence(0);
        bool ok1 = cache.grow_sequence(0, KVCacheConfig{}.block_size * 3);  // consumes 3 of 4 -- well past the "reserve"
        check(ok1, "grow_sequence succeeds past the watermark threshold -- it is NOT enforced by grow_sequence itself");
        check(!cache.has_admission_headroom(), "the advisory signal correctly reflects low headroom now");
        // But growing the SAME (already-admitted) sequence further must still work if capacity allows:
        bool ok2 = cache.grow_sequence(0, KVCacheConfig{}.block_size * 4);
        check(ok2, "growing an ALREADY-RUNNING sequence is never blocked by the watermark -- only new-sequence "
                   "admission decisions are meant to consult has_admission_headroom()");
    }

    // --- Interaction with LRU eviction: evictable pool counts toward headroom. ---
    {
        KVCacheConfig cfg = make_config(/*watermark=*/0.25);
        cfg.enable_lru_eviction = true;
        PagedKVCache cache(cfg, 8);
        const int32_t bs = KVCacheConfig{}.block_size;

        cache.begin_sequence(0);
        cache.grow_sequence(0, bs * 6);  // consume 6 of 8 -> 2 truly free (25%, at threshold)
        check(!cache.has_admission_headroom(), "at the watermark with 0 evictable blocks yet");

        cache.end_sequence(0);  // frees all 6 blocks into the EVICTABLE pool (LRU enabled)
        check(cache.num_evictable_blocks() == 6, "6 blocks now sit in the evictable pool");
        check(cache.num_free_blocks() == 8, "num_free_blocks() counts the evictable pool -- back to full capacity");
        check(cache.has_admission_headroom(),
              "with LRU eviction enabled, evictable (reclaimable) blocks count toward admission headroom too");
    }

    if (g_failures == 0) {
        std::printf("OK: %d checks passed\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "FAILED: %d/%d checks failed\n", g_failures, g_checks);
    return 1;
}
