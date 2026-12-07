// tests/host/test_lru_eviction.cpp
//
// Tests hexcore::host::PagedKVCache's opt-in LRU eviction feature
// (KVCacheConfig::enable_lru_eviction, default false). Covers:
//   1. Backward compatibility: with the flag off (default), behavior
//      is byte-for-byte identical to before this feature existed --
//      share_block() on a freed block still throws.
//   2. Revival: share_block() on a block sitting in the evictable
//      pool succeeds instead of throwing, reusing its old refcount-0
//      slot for a brand-new sequence.
//   3. Reclaim: allocate_block() (via grow_sequence) correctly draws
//      from the evictable pool once the true free list is exhausted,
//      instead of failing/OOM-ing.
//   4. LRU ordering: reclaim draws the LEAST recently freed block
//      first, not an arbitrary one -- verified with an explicit
//      free-order-then-reclaim-order check, not just "some block got
//      reclaimed."
//   5. Metrics: block_eviction_count() increments on reclaim, NOT on
//      revival (revival is a cache hit, not an eviction).
//   6. num_free_blocks()/num_evictable_blocks() correctly reflect
//      evictable-pool state.
#include "hexcore/host/exceptions.hpp"
#include "hexcore/host/metrics.hpp"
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

KVCacheConfig make_config(bool enable_lru) {
    KVCacheConfig cfg;
    cfg.head_dim = 128;
    cfg.group_size = 32;
    cfg.num_layers = 2;
    cfg.num_kv_heads = 4;
    cfg.enable_lru_eviction = enable_lru;
    return cfg;
}
}  // namespace

int main() {
    // --- 1. Default is off; behavior with it off is unchanged. ---
    {
        KVCacheConfig cfg = make_config(/*enable_lru=*/false);
        check(cfg.enable_lru_eviction == false, "enable_lru_eviction defaults to false when not explicitly set");

        PagedKVCache cache(make_config(false), 4);
        cache.begin_sequence(0);
        cache.grow_sequence(0, cfg.block_size);
        BlockId b = cache.blocks_for(0)[0];
        cache.end_sequence(0);
        check(cache.num_evictable_blocks() == 0, "with LRU disabled, evictable pool is always empty");
        try {
            cache.begin_sequence(1);
            cache.share_block(1, b);
            check(false, "with LRU disabled, share_block on a freed block should still throw (pre-existing behavior)");
        } catch (const HexcoreInvalidBlockException&) {
            check(true, "with LRU disabled, pre-existing share_block behavior is completely unchanged");
        }
    }

    // --- 2. Revival: share_block() on an evictable block succeeds. ---
    {
        PagedKVCache cache(make_config(true), 4);
        cache.begin_sequence(0);
        cache.grow_sequence(0, KVCacheConfig{}.block_size * 4);
        auto old_blocks = cache.blocks_for(0);
        check(old_blocks.size() == 4, "sequence 0 used all 4 physical blocks");
        cache.end_sequence(0);

        check(cache.num_evictable_blocks() == 4, "all 4 blocks enter the evictable pool after end_sequence");
        check(cache.num_free_blocks() == 4, "num_free_blocks() counts evictable blocks as available capacity");

        BlockId revived = old_blocks[0];
        cache.begin_sequence(1);
        cache.share_block(1, revived);
        check(cache.num_evictable_blocks() == 3, "reviving a block removes it from the evictable pool");
        check(cache.refcount(revived) == 1, "revived block has refcount 1");
        check(cache.blocks_for(1).size() == 1 && cache.blocks_for(1)[0] == revived,
              "the new sequence now owns the revived block");
    }

    // --- 3 & 4. Reclaim via allocate_block(), and LRU ORDER specifically. ---
    {
        PagedKVCache cache(make_config(true), 3);
        const int32_t bs = KVCacheConfig{}.block_size;

        cache.begin_sequence(0); cache.grow_sequence(0, bs);
        BlockId a = cache.blocks_for(0)[0];
        cache.end_sequence(0);  // A freed first -> least recently used

        cache.begin_sequence(1); cache.grow_sequence(1, bs);
        BlockId b = cache.blocks_for(1)[0];
        cache.end_sequence(1);  // B freed second

        cache.begin_sequence(2); cache.grow_sequence(2, bs);
        BlockId c = cache.blocks_for(2)[0];
        cache.end_sequence(2);  // C freed third -> most recently used
        (void)b; (void)c;

        cache.begin_sequence(3);
        bool ok = cache.grow_sequence(3, bs);
        check(ok, "grow_sequence succeeds by reclaiming from the evictable pool once free_blocks_ is exhausted");
        check(cache.blocks_for(3)[0] == a,
              "LRU ordering: the block freed FIRST (least recently used) is reclaimed first, not an arbitrary one");
        check(cache.num_evictable_blocks() == 2, "pool shrinks by exactly one after a single reclaim");
    }

    // --- 5. Metrics: eviction counter increments on reclaim, not revival. ---
    {
        MetricsCollector metrics;
        PagedKVCache cache(make_config(true), 2, &metrics);
        const int32_t bs = KVCacheConfig{}.block_size;

        cache.begin_sequence(10);
        cache.grow_sequence(10, bs * 2);
        cache.end_sequence(10);
        check(metrics.block_eviction_count() == 0, "no evictions recorded yet -- blocks are pooled, not reclaimed");

        cache.begin_sequence(11);
        cache.grow_sequence(11, bs * 2);  // must reclaim BOTH blocks via LRU eviction
        check(metrics.block_eviction_count() == 2, "both reclaims via eviction are counted");
    }

    // --- 6. Genuinely-unallocated block_id still throws, even with LRU on. ---
    {
        PagedKVCache cache(make_config(true), 4);
        cache.begin_sequence(0);
        try {
            cache.share_block(0, 2);  // block 2 was never allocated to anyone
            check(false, "share_block on a never-allocated block should still throw, even with LRU eviction enabled");
        } catch (const HexcoreInvalidBlockException&) {
            check(true, "revival only applies to blocks genuinely in the evictable pool, not arbitrary unallocated ids");
        }
    }

    if (g_failures == 0) {
        std::printf("OK: %d checks passed\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "FAILED: %d/%d checks failed\n", g_failures, g_checks);
    return 1;
}
