// tests/host/test_copy_on_write.cpp
//
// Tests hexcore::host::PagedKVCache::copy_on_write_block() /
// try_copy_on_write_block() -- the bookkeeping half of copy-on-write
// for blocks shared via share_block() (e.g. prefix-cache sharing, or
// fork-style branching such as beam search).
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

KVCacheConfig make_config() {
    KVCacheConfig cfg;
    cfg.head_dim = 128;
    cfg.group_size = 32;
    cfg.num_layers = 2;
    cfg.num_kv_heads = 4;
    return cfg;
}
}  // namespace

int main() {
    // --- Sole owner: returns the SAME block_id, no new allocation. ---
    {
        PagedKVCache cache(make_config(), 10);
        cache.begin_sequence(0);
        cache.grow_sequence(0, KVCacheConfig{}.block_size);
        BlockId b = cache.blocks_for(0)[0];
        check(cache.refcount(b) == 1, "freshly allocated block has refcount 1");

        BlockId result = cache.copy_on_write_block(0, b);
        check(result == b, "sole-owner COW returns the SAME block_id unchanged");
        check(cache.refcount(b) == 1, "refcount unchanged after a no-op COW");
        check(cache.num_free_blocks() == 9, "no new block was allocated for the sole-owner case");
    }

    // --- Shared block: returns a NEW block_id, refcounts update correctly. ---
    {
        PagedKVCache cache(make_config(), 10);
        cache.begin_sequence(0);
        cache.grow_sequence(0, KVCacheConfig{}.block_size);
        BlockId shared = cache.blocks_for(0)[0];

        cache.begin_sequence(1);
        cache.share_block(1, shared);  // now shared: refcount 2, owned by seq 0 and seq 1
        check(cache.refcount(shared) == 2, "block shared between two sequences has refcount 2");

        BlockId new_block = cache.copy_on_write_block(1, shared);
        check(new_block != shared, "COW on a shared block returns a DIFFERENT (newly allocated) block_id");
        check(cache.refcount(shared) == 1, "old block's refcount drops back to 1 (seq 0 still owns it)");
        check(cache.refcount(new_block) == 1, "new block starts with refcount 1 (seq 1's sole copy)");
        check(cache.blocks_for(1)[0] == new_block, "seq 1's block list now points at the new block");
        check(cache.blocks_for(0)[0] == shared, "seq 0's block list is UNCHANGED -- only the calling sequence's view was copied");
    }

    // --- Splicing preserves logical position (multi-block sequence). ---
    {
        PagedKVCache cache(make_config(), 10);
        const int32_t bs = KVCacheConfig{}.block_size;
        cache.begin_sequence(0);
        cache.grow_sequence(0, bs * 3);  // 3 logical blocks
        auto original = cache.blocks_for(0);
        check(original.size() == 3, "sequence 0 has 3 logical blocks");

        cache.begin_sequence(1);
        cache.share_block(1, original[1]);  // seq 1 shares only the MIDDLE block
        BlockId new_middle = cache.copy_on_write_block(1, original[1]);

        auto after = cache.blocks_for(1);
        check(after.size() == 1, "seq 1 still has exactly 1 logical block after COW (no extras added/removed)");
        check(after[0] == new_middle, "the COW'd block replaces the original at seq 1's (only) logical position");
        // Sanity: seq 0's original 3-block list is completely untouched.
        auto seq0_after = cache.blocks_for(0);
        check(seq0_after.size() == 3 && seq0_after[0] == original[0] &&
              seq0_after[1] == original[1] && seq0_after[2] == original[2],
              "seq 0's block list and logical ordering are completely unaffected by seq 1's COW");
    }

    // --- Error paths ---
    {
        PagedKVCache cache(make_config(), 10);
        try {
            cache.copy_on_write_block(999, 0);  // unknown sequence
            check(false, "COW on an unknown sequence should throw");
        } catch (const std::invalid_argument&) {
            check(true, "COW on an unknown sequence throws std::invalid_argument");
        }

        cache.begin_sequence(0);
        cache.grow_sequence(0, KVCacheConfig{}.block_size);
        BlockId owned = cache.blocks_for(0)[0];

        cache.begin_sequence(1);
        try {
            cache.copy_on_write_block(1, owned);  // block exists but doesn't belong to seq 1
            check(false, "COW on a block not owned by the given sequence should throw");
        } catch (const std::invalid_argument&) {
            check(true, "COW correctly rejects a block_id not in the calling sequence's own block list");
        }
    }

    // --- noexcept variant: success and OOM paths ---
    {
        PagedKVCache cache(make_config(), 2);  // only 2 physical blocks
        cache.begin_sequence(0);
        cache.grow_sequence(0, KVCacheConfig{}.block_size);  // consumes block X; 1 free left
        BlockId b = cache.blocks_for(0)[0];

        auto r1 = cache.try_copy_on_write_block(0, b);
        check(r1.ok() && r1.value == b, "try_copy_on_write_block: sole-owner case returns kOk with the same block_id");

        cache.begin_sequence(1);
        cache.share_block(1, b);  // shared now (refcount 2); sharing doesn't consume the free pool, still 1 free

        cache.begin_sequence(2);
        cache.grow_sequence(2, KVCacheConfig{}.block_size);  // genuinely consumes the LAST free block; now 0 free

        // Now: 0 free blocks, and `b` has refcount 2 -- COW must fail cleanly (no capacity for a copy).
        auto r2 = cache.try_copy_on_write_block(1, b);
        check(!r2.ok() && r2.status == HexcoreStatus::kOutOfMemory,
              "try_copy_on_write_block: OOM (no free block for the copy) returns kOutOfMemory, does not throw");
        check(cache.refcount(b) == 2, "a failed COW attempt leaves refcounts completely unchanged (no partial mutation)");
    }

    // --- Metrics: COW copy counts as a cache MISS (had to actually copy), not a hit. ---
    {
        MetricsCollector metrics;
        PagedKVCache cache(make_config(), 10, &metrics);
        cache.begin_sequence(0);
        cache.grow_sequence(0, KVCacheConfig{}.block_size);
        BlockId b = cache.blocks_for(0)[0];
        cache.begin_sequence(1);
        cache.share_block(1, b);  // this IS a cache hit (reuse without copy)
        check(metrics.cache_hits() == 1, "share_block() itself is recorded as a cache hit");
        const uint64_t misses_before_cow = metrics.cache_misses();

        cache.copy_on_write_block(1, b);  // this is NOT a hit -- had to allocate + conceptually copy
        check(metrics.cache_misses() == misses_before_cow + 1,
              "a real COW (shared -> new block) adds exactly one cache miss");
    }

    if (g_failures == 0) {
        std::printf("OK: %d checks passed\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "FAILED: %d/%d checks failed\n", g_failures, g_checks);
    return 1;
}
