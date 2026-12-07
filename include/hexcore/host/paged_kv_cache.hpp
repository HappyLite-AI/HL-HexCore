// hexcore/host/paged_kv_cache.hpp
//
// CPU-side block allocator for HexCore's paged KV-cache. This owns
// *logical* bookkeeping only (which physical block IDs are free, which
// sequence owns which blocks, refcounts for prefix-cache sharing). It
// does not itself call cudaMalloc / own device memory -- the caller is
// expected to allocate one flat device buffer of
// `config.bytes_per_block() * num_phys_blocks` bytes (this repo has no
// CUDA toolkit available to compile/link cudaMalloc calls against in
// this environment; see the integration note at the bottom of this
// file for exactly what the caller needs to do on a real CUDA machine).
//
// The `export_block_table()` method produces flattened arrays in
// EXACTLY the layout `hexcore::cuda::DeviceBlockTable` expects
// (see include/hexcore/cuda/paged_attention_kernel.cuh):
//   block_ids:       [num_seqs * max_logical_blocks_per_seq], row-major
//   seq_num_tokens:  [num_seqs]
// so they can be memcpy'd to device as-is.
#pragma once

#include "hexcore/host/exceptions.hpp"
#include "hexcore/host/kv_cache_config.hpp"
#include "hexcore/host/metrics.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <list>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace hexcore::host {

using SeqId = int64_t;

/// Block identifier. Deliberately SIGNED (not size_t/uint32_t):
/// -1 is used throughout this file and DeviceBlockTable as a sentinel
/// meaning "no block / invalid / unused slot" (see
/// `Result<int32_t>{HexcoreStatus::kInvalidBlockId, -1}` and
/// `table.block_ids.assign(..., -1)` below). This is a real design
/// decision, not an oversight: switching to an unsigned type would
/// require either UINT32_MAX-as-sentinel (loses the "any negative
/// value is obviously wrong" property under casual inspection/logging)
/// or a separate std::optional<uint32_t>/bool-flag wrapper at every
/// call site. As a consequence, indexing refcount_ (a
/// std::vector<int32_t>) with a BlockId triggers -Wsign-conversion
/// under strict warning flags; see to_index() in PagedKVCache below
/// for the single, centralized, assert-guarded place this conversion
/// happens, rather than scattering static_cast<size_t>(...) across
/// every call site.
using BlockId = int32_t;

/// Flattened, upload-ready block table. Field names/layout match
/// hexcore::cuda::DeviceBlockTable exactly.
struct DeviceBlockTable {
    std::vector<int32_t> block_ids;       // [num_seqs * max_logical_blocks_per_seq]
    std::vector<int32_t> seq_num_tokens;  // [num_seqs]
    int32_t max_logical_blocks_per_seq = 0;
    int32_t num_seqs = 0;
};

/// @brief CPU-side block allocator for HexCore's paged KV-cache.
///
/// Owns *logical* bookkeeping only (which physical block IDs are
/// free, which sequence owns which blocks, refcounts for
/// prefix-cache sharing). Does not itself call `cudaMalloc` / own
/// device memory -- the caller allocates one flat device buffer of
/// `config.bytes_per_block() * num_phys_blocks` bytes and this class
/// tells it, via export_block_table(), which block IDs belong to
/// which sequence in that buffer.
///
/// @par Thread safety: NOT thread-safe. Every method mutates plain
/// (non-atomic, unsynchronized) `std::vector`/`std::unordered_map`/
/// `std::list` state (`refcount_`, `free_blocks_`, `seq_blocks_`,
/// `lru_evictable_`). Calling ANY two methods on the same instance
/// concurrently from different threads -- even two calls that look
/// "read-only," like `refcount()` racing a `share_block()` -- is a
/// data race (undefined behavior), not merely an inconsistent
/// result. This was previously undocumented; verified empirically
/// under ThreadSanitizer (see `tests/host/test_concurrent_misuse.cpp`
/// and `ADVERSARIAL_TESTING_REPORT.md`'s "Session 4" for the exact
/// races TSan reports when this documented contract is violated).
/// If concurrent access from multiple threads is required, the
/// caller must provide external synchronization (e.g. a mutex around
/// every call into a shared `PagedKVCache` instance) -- this class
/// does not and will not do it internally, since a single global lock
/// would defeat the entire point of a low-latency allocator on the
/// hot path. Contrast with `SpeculativeAllocator`/`LockFreeRingBuffer`
/// (`speculative_prefetch.hpp`), which ARE specifically designed and
/// verified for lock-free concurrent SPSC access -- that safety
/// property does not extend to `PagedKVCache` itself.
class PagedKVCache {
public:
    // `metrics`, if non-null, must outlive this PagedKVCache. Passing
    // nullptr (the default) disables all instrumentation with zero
    // overhead beyond a single null check per call -- attaching a
    // MetricsCollector is opt-in, not mandatory.
    //
    // ADVERSARIAL TESTING FINDING (see ADVERSARIAL_TESTING_REPORT.md,
    // "Session 3: the OOM-killer danger zone" -- read this before
    // assuming an out-of-memory num_phys_blocks request fails safely):
    // for a TRULY absurd request (e.g. num_phys_blocks near
    // INT32_MAX), the underlying std::vector allocations throw a
    // clean, catchable std::bad_alloc, exactly as you'd expect. But
    // for a request that's large-but-not-absurd relative to actual
    // available system memory (empirically, in one measured
    // environment with ~3.8GB available: requests needing roughly
    // 4-9GB), Linux's memory overcommit lets the initial allocation
    // "succeed" (virtual address space only), and the SIGKILL from
    // the kernel's OOM killer arrives instead -- DURING this
    // constructor's vector zero-initialization, when those pages are
    // actually touched. This bypasses C++ exception handling
    // entirely: no catch block anywhere in the calling process runs;
    // the whole process is terminated. There is currently no
    // mitigation in this constructor for that danger zone (e.g. no
    // proactive check against available system memory before
    // allocating) -- num_phys_blocks validation here only catches
    // "non-positive," not "plausible but will exceed real available
    // memory." A caller computing num_phys_blocks from
    // untrusted/miscalculated input should validate it against known
    // available memory themselves if they need a guarantee against
    // this failure mode; this constructor cannot fully protect
    // against it on its own.
    PagedKVCache(KVCacheConfig config, int32_t num_phys_blocks, MetricsCollector* metrics = nullptr)
        // KVCacheConfig is trivially copyable (a handful of ints/an
        // enum, no heap-owned members) -- std::move() here would
        // compile to an ordinary copy either way, so omitting it is
        // not a missed optimization, just accurate about what's
        // actually happening (was previously flagged by
        // performance-move-const-arg for implying a move that
        // couldn't occur).
        : config_(config), num_phys_blocks_(num_phys_blocks), metrics_(metrics) {
        config_.validate();
        if (num_phys_blocks_ <= 0) {
            throw std::invalid_argument("num_phys_blocks must be positive");
        }
        free_blocks_.reserve(num_phys_blocks_);
        // Push in descending order so allocate_block() pops low IDs
        // first -- keeps the physical arena compact/low-address-first,
        // which is a friendlier access pattern for profiling and makes
        // test output deterministic.
        for (int32_t i = num_phys_blocks_ - 1; i >= 0; --i) {
            free_blocks_.push_back(i);
        }
        refcount_.assign(num_phys_blocks_, 0);
        if (metrics_) metrics_->set_active_block_count(0);
    }

    const KVCacheConfig& config() const { return config_; }
    int32_t num_phys_blocks() const { return num_phys_blocks_; }
    // With LRU eviction enabled, blocks sitting in the evictable pool
    // ARE allocatable right now (allocate_block() will reclaim the LRU
    // one once the true free list is exhausted) -- so they count as
    // "free" for capacity-planning purposes. Without LRU eviction
    // (the default), this is exactly free_blocks_.size(), unchanged
    // from before this feature existed.
    int32_t num_free_blocks() const {
        return static_cast<int32_t>(free_blocks_.size() + lru_evictable_.size());
    }

    // Blocks currently sitting in the LRU-evictable pool: refcount 0,
    // not yet reclaimed, still revivable via share_block() (only ever
    // nonzero when config().enable_lru_eviction is true). Distinct
    // from num_free_blocks() (which includes these PLUS the
    // never-touched/explicitly-evicted free list) for callers who
    // want to distinguish "truly free" from "recently freed, still
    // has old data, revivable" capacity.
    int32_t num_evictable_blocks() const { return static_cast<int32_t>(lru_evictable_.size()); }

    // Advisory admission-control signal for a higher-level scheduler
    // deciding whether to admit a BRAND NEW sequence (see
    // KVCacheConfig::admission_watermark_fraction's doc comment for
    // the full rationale on why this is advisory-only and does not
    // itself block grow_sequence()).
    //
    // Returns true (headroom available, safe to admit new work) when
    // the watermark is disabled (admission_watermark_fraction == 0.0,
    // the default) or when free capacity is still above the
    // configured reserve fraction. Returns false once free capacity
    // (num_free_blocks(), which already includes the LRU-evictable
    // pool when that's enabled) has dropped to or below the reserve.
    bool has_admission_headroom() const noexcept {
        if (config_.admission_watermark_fraction <= 0.0) {
            return true;  // watermark disabled -- always report headroom, matching pre-existing behavior
        }
        const double free_fraction =
            static_cast<double>(num_free_blocks()) / static_cast<double>(num_phys_blocks_);
        return free_fraction > config_.admission_watermark_fraction;
    }
    MetricsCollector* metrics() const noexcept { return metrics_; }

    // Registers a new sequence with zero tokens / zero blocks. Throws
    // if seq_id already exists.
    void begin_sequence(SeqId seq_id) {
        if (seq_blocks_.count(seq_id)) {
            throw std::invalid_argument("sequence already exists");
        }
        seq_blocks_[seq_id] = {};
        seq_num_tokens_[seq_id] = 0;
    }

    // noexcept status-code variant of begin_sequence. Never throws.
    HexcoreStatus try_begin_sequence(SeqId seq_id) noexcept {
        if (seq_blocks_.count(seq_id)) return HexcoreStatus::kSequenceAlreadyExists;
        try {
            begin_sequence(seq_id);
            return HexcoreStatus::kOk;
        } catch (...) {
            return HexcoreStatus::kUnknownError;
        }
    }

    bool has_sequence(SeqId seq_id) const { return seq_blocks_.count(seq_id) != 0; }

    // Grows a sequence to `new_num_tokens`, allocating whatever
    // additional physical blocks are needed. Safe to call repeatedly
    // as decode progresses (typical usage: +1 token per decode step).
    // Returns false (and allocates nothing) if there are not enough
    // free physical blocks -- caller should trigger eviction/preemption
    // in that case rather than treating it as a hard error. This is
    // the "safe" (non-throwing-on-OOM) path; see grow_sequence_or_throw
    // below if you'd rather get a HexcoreOOMException instead of a bool.
    bool grow_sequence(SeqId seq_id, int32_t new_num_tokens) {
        auto it = seq_blocks_.find(seq_id);
        if (it == seq_blocks_.end()) {
            throw std::invalid_argument("unknown sequence; call begin_sequence first");
        }
        const int32_t old_num_tokens = seq_num_tokens_.at(seq_id);
        if (new_num_tokens < old_num_tokens) {
            throw std::invalid_argument("grow_sequence: new_num_tokens must not decrease "
                                         "(use truncate_sequence to shrink)");
        }
        std::vector<BlockId>& blocks = it->second;
        // safe_blocks_needed (not raw (x + block_size - 1) / block_size)
        // -- see its doc comment for the adversarial-input overflow bug
        // this specifically fixes.
        const int32_t needed_blocks = safe_blocks_needed(new_num_tokens, config_.block_size);
        const int32_t blocks_to_alloc = needed_blocks - static_cast<int32_t>(blocks.size());

        if (blocks_to_alloc > num_free_blocks()) {
            return false; // caller should evict/preempt and retry
        }
        if (blocks_to_alloc > 0) {
            const auto alloc_start = std::chrono::steady_clock::now();
            for (int32_t i = 0; i < blocks_to_alloc; ++i) {
                blocks.push_back(allocate_block());
            }
            if (metrics_) {
                metrics_->record_allocation_latency(std::chrono::steady_clock::now() - alloc_start);
                // A fresh physical allocation is, by definition, KV data
                // that had to be materialized rather than reused from an
                // already-resident block -- record it as a cache miss.
                // (share_block(), below, is the corresponding hit path.)
                metrics_->record_cache_miss();
            }
        }
        seq_num_tokens_[seq_id] = new_num_tokens;
        return true;
    }

    // Same as grow_sequence, but throws HexcoreOOMException instead of
    // returning false when there aren't enough free physical blocks.
    // Use this at call sites where running out of KV-cache space is a
    // genuine error to propagate/log rather than a routine
    // "preempt and retry" signal the caller already handles.
    void grow_sequence_or_throw(SeqId seq_id, int32_t new_num_tokens) {
        if (!grow_sequence(seq_id, new_num_tokens)) {
            throw HexcoreOOMException(
                "grow_sequence: only " + std::to_string(num_free_blocks()) +
                " free block(s) available; cannot grow sequence " + std::to_string(seq_id) +
                " to " + std::to_string(new_num_tokens) + " tokens");
        }
    }

    // noexcept status-code variant of grow_sequence, for callers that
    // cannot use exceptions. Never throws.
    HexcoreStatus try_grow_sequence(SeqId seq_id, int32_t new_num_tokens) noexcept {
        if (!has_sequence(seq_id)) return HexcoreStatus::kUnknownSequence;
        try {
            if (new_num_tokens < seq_num_tokens_.at(seq_id)) {
                return HexcoreStatus::kInvalidArgument;
            }
            return grow_sequence(seq_id, new_num_tokens) ? HexcoreStatus::kOk
                                                           : HexcoreStatus::kOutOfMemory;
        } catch (...) {
            // Defense in depth: has_sequence() already checked existence
            // above, so this should be unreachable, but a noexcept method
            // must never let an exception escape regardless.
            return HexcoreStatus::kUnknownError;
        }
    }

    // Shrinks a sequence's logical length. Any physical blocks that are
    // no longer needed (their refcount reaches zero after release) are
    // returned to the free list.
    void truncate_sequence(SeqId seq_id, int32_t new_num_tokens) {
        auto it = seq_blocks_.find(seq_id);
        if (it == seq_blocks_.end()) {
            throw std::invalid_argument("unknown sequence");
        }
        const int32_t old_num_tokens = seq_num_tokens_.at(seq_id);
        if (new_num_tokens > old_num_tokens) {
            throw std::invalid_argument("truncate_sequence: new_num_tokens must not increase");
        }
        std::vector<BlockId>& blocks = it->second;
        const int32_t keep_blocks =
            (new_num_tokens == 0) ? 0 : safe_blocks_needed(new_num_tokens, config_.block_size);
        while (static_cast<int32_t>(blocks.size()) > keep_blocks) {
            release_block(blocks.back());
            blocks.pop_back();
        }
        seq_num_tokens_[seq_id] = new_num_tokens;
    }

    // noexcept status-code variant of truncate_sequence. Never throws.
    HexcoreStatus try_truncate_sequence(SeqId seq_id, int32_t new_num_tokens) noexcept {
        if (!has_sequence(seq_id)) return HexcoreStatus::kUnknownSequence;
        try {
            if (new_num_tokens > seq_num_tokens_.at(seq_id)) {
                return HexcoreStatus::kInvalidArgument;
            }
            truncate_sequence(seq_id, new_num_tokens);
            return HexcoreStatus::kOk;
        } catch (...) {
            return HexcoreStatus::kUnknownError;
        }
    }

    // Frees every block owned by seq_id and forgets the sequence.
    void end_sequence(SeqId seq_id) {
        auto it = seq_blocks_.find(seq_id);
        if (it == seq_blocks_.end()) {
            throw std::invalid_argument("unknown sequence");
        }
        for (BlockId b : it->second) release_block(b);
        seq_blocks_.erase(it);
        seq_num_tokens_.erase(seq_id);
    }

    // noexcept status-code variant of end_sequence. Never throws.
    HexcoreStatus try_end_sequence(SeqId seq_id) noexcept {
        if (!has_sequence(seq_id)) return HexcoreStatus::kUnknownSequence;
        try {
            end_sequence(seq_id);
            return HexcoreStatus::kOk;
        } catch (...) {
            return HexcoreStatus::kUnknownError;
        }
    }

    // Prefix-cache sharing: bump the refcount on a block another
    // sequence already owns, and attach it to seq_id's block list at
    // the given logical position (used when two sequences share a
    // common prompt prefix and HexCore wants to avoid recomputing /
    // reallocating those blocks). Caller is responsible for ensuring
    // seq_id's block list is contiguous (this only appends).
    //
    // Throws HexcoreInvalidBlockException (not std::invalid_argument)
    // for bad block_ids -- this is the "noto'g'ri block_id" case
    // callers should specifically be able to catch/branch on.
    //
    // ADVERSARIAL TESTING FINDING (see ADVERSARIAL_TESTING_REPORT.md,
    // "Session 3: unbounded share_block() growth"): this method has
    // NO cap on how many times it can be called for the same
    // (seq_id, block_id) pair, and each call unconditionally appends
    // to seq_id's block list AND increments refcount_ -- both
    // std::vector<int32_t> (int32_t won't wrap in practice long
    // before this happens; the vector's own heap growth is the real
    // limit). A caller bug that redundantly calls share_block() in a
    // loop (e.g. a retry path that doesn't advance past the call it
    // already made) will grow that sequence's block list without
    // bound and eventually throw std::bad_alloc -- measured in this
    // session at ~4 bytes RSS growth per call, so roughly 250M calls
    // per GB of available memory. This IS a clean, catchable
    // exception (not memory corruption or UB -- verified under
    // ASan/UBSan), so it fails safely, but there is currently no
    // earlier/cheaper signal (e.g. a sanity cap tied to expected
    // sequence length) that would catch the caller bug before memory
    // pressure does. Deliberately left as documentation-only for now
    // (no behavior change) -- adding a cap is a real API contract
    // change (a new exception condition on a previously-unbounded
    // method) that needs a deliberate decision on what a reasonable
    // cap even is, not a silent addition.
    //
    // LRU EVICTION INTERACTION (only when config().enable_lru_eviction
    // is true): a block_id with refcount 0 is not automatically
    // rejected here anymore -- if that block is still sitting in the
    // LRU-evictable pool (i.e. it was freed but hasn't been reclaimed
    // by allocate_block() for a different purpose yet), this REVIVES
    // it instead of throwing: removes it from the evictable pool,
    // sets refcount to 1, and attaches it to seq_id exactly like a
    // normal share. This is the mechanism that lets a brand-new
    // sequence reuse a block from a sequence that already called
    // end_sequence(), extending prefix-cache-style reuse beyond a
    // single sequence's lifetime. Still throws
    // HexcoreInvalidBlockException for a block_id that was NEVER
    // allocated, or one that WAS allocated but has already been
    // reclaimed/reused for something else (refcount 0 and not in the
    // evictable pool) -- revival only applies to blocks genuinely
    // still holding their old data, unreclaimed.
    void share_block(SeqId seq_id, BlockId block_id) {
        auto it = seq_blocks_.find(seq_id);
        if (it == seq_blocks_.end()) {
            throw std::invalid_argument("unknown sequence; call begin_sequence first");
        }
        if (block_id < 0 || block_id >= num_phys_blocks_) {
            throw HexcoreInvalidBlockException(
                "share_block: block_id " + std::to_string(block_id) +
                " out of range [0, " + std::to_string(num_phys_blocks_) + ")");
        }
        if (refcount_[to_index(block_id)] == 0) {
            auto lru_it = lru_position_.find(block_id);
            if (config_.enable_lru_eviction && lru_it != lru_position_.end()) {
                // Revive: pull it out of the evictable pool, hand it
                // to this sequence exactly as if freshly allocated.
                lru_evictable_.erase(lru_it->second);
                lru_position_.erase(lru_it);
                refcount_[to_index(block_id)] = 1;
                if (metrics_) metrics_->increment_active_blocks(1);
                // fall through to the common "attach to sequence" path below
            } else {
                throw HexcoreInvalidBlockException(
                    "share_block: block " + std::to_string(block_id) +
                    " is not currently allocated to anyone");
            }
        } else {
            refcount_[to_index(block_id)]++;
        }
        it->second.push_back(block_id);
        // Reusing an already-resident block instead of allocating a new
        // one is exactly what a cache hit means for this allocator --
        // true whether this was a normal share (refcount was already
        // >0) or an LRU revival (refcount was 0 but data was still
        // there, unreclaimed): either way, the caller avoided a fresh
        // allocation by reusing existing content.
        if (metrics_) metrics_->record_cache_hit();
    }

    // Copy-on-write bookkeeping for a block shared via share_block()
    // (e.g. prefix-cache sharing, or fork-style branching such as
    // beam search). Returns the BlockId seq_id should actually WRITE
    // new KV data into:
    //   - refcount == 1 (seq_id is the sole owner): returns block_id
    //     UNCHANGED. Safe to write in place -- no other sequence can
    //     observe the change.
    //   - refcount > 1 (shared with at least one other sequence):
    //     allocates a NEW block, splices it into seq_id's block list
    //     at the SAME logical position block_id occupied (so token
    //     ordering within the sequence is preserved), releases
    //     seq_id's reference to the old block (safe -- refcount was
    //     >1 before this, so it cannot reach 0 here), and returns the
    //     new BlockId.
    //
    // IMPORTANT -- what this does NOT do: HexCore owns only
    // block-ID bookkeeping, never the actual KV-data memory (see this
    // file's header comment -- the caller owns one flat device/host
    // buffer sized externally). When this returns a NEW block_id
    // different from the one passed in, THE CALLER is responsible for
    // physically copying the old block's KV data into the new
    // block's backing memory (e.g. a cudaMemcpyAsync on the same
    // stream that will next write to it) BEFORE writing new data --
    // this method only handles the bookkeeping half of copy-on-write,
    // matching this class's scope everywhere else.
    //
    // Throws std::invalid_argument if seq_id is unknown, or if
    // block_id is not currently in seq_id's own block list (this is
    // deliberately stricter than share_block()'s range check -- COW
    // only makes sense for a block seq_id actually already owns a
    // logical position for for).
    BlockId copy_on_write_block(SeqId seq_id, BlockId block_id) {
        auto it = seq_blocks_.find(seq_id);
        if (it == seq_blocks_.end()) {
            throw std::invalid_argument("copy_on_write_block: unknown sequence; call begin_sequence first");
        }
        if (block_id < 0 || block_id >= num_phys_blocks_) {
            throw HexcoreInvalidBlockException(
                "copy_on_write_block: block_id " + std::to_string(block_id) +
                " out of range [0, " + std::to_string(num_phys_blocks_) + ")");
        }
        auto& blocks = it->second;
        auto pos = std::find(blocks.begin(), blocks.end(), block_id);
        if (pos == blocks.end()) {
            throw std::invalid_argument(
                "copy_on_write_block: block " + std::to_string(block_id) +
                " is not in sequence " + std::to_string(seq_id) + "'s block list");
        }
        if (refcount_[to_index(block_id)] == 1) {
            return block_id;  // sole owner -- safe to write in place, no copy needed
        }
        // Shared: allocate a fresh block, splice it in at the exact
        // same logical position (*pos = ...), release this
        // sequence's reference to the old block. allocate_block()
        // runs first specifically so that if it throws (OOM), we
        // haven't mutated blocks_ or released anything yet --
        // seq_id's state is left completely unchanged on failure.
        BlockId new_block = allocate_block();
        *pos = new_block;
        release_block(block_id);  // safe: refcount was >1 here, so this only decrements, never frees/evicts
        if (metrics_) metrics_->record_cache_miss();  // had to actually copy, couldn't reuse the shared block in place
        return new_block;
    }

    // noexcept status-code variant of copy_on_write_block(). Never throws.
    Result<BlockId> try_copy_on_write_block(SeqId seq_id, BlockId block_id) noexcept {
        auto it = seq_blocks_.find(seq_id);
        if (it == seq_blocks_.end()) {
            return Result<BlockId>{HexcoreStatus::kUnknownSequence, -1};
        }
        if (block_id < 0 || block_id >= num_phys_blocks_) {
            return Result<BlockId>{HexcoreStatus::kInvalidBlockId, -1};
        }
        auto& blocks = it->second;
        auto pos = std::find(blocks.begin(), blocks.end(), block_id);
        if (pos == blocks.end()) {
            return Result<BlockId>{HexcoreStatus::kInvalidBlockId, -1};
        }
        if (refcount_[to_index(block_id)] == 1) {
            return Result<BlockId>{HexcoreStatus::kOk, block_id};
        }
        if (num_free_blocks() == 0) {
            return Result<BlockId>{HexcoreStatus::kOutOfMemory, -1};
        }
        // allocate_block() cannot reach its OOM throw path given the
        // num_free_blocks() check just above (single-threaded, nothing
        // between that check and this call can shrink capacity) --
        // but this function is noexcept, and allocate_block() is not.
        // Rather than rely purely on that invariant (which a future
        // change to allocate_block() could silently violate, turning
        // this into a std::terminate() landmine -- caught by cppcheck's
        // throwInNoexceptFunction during this session's static analysis
        // pass, not by inspection), defensively catch here too.
        try {
            BlockId new_block = allocate_block();
            *pos = new_block;
            release_block(block_id);
            if (metrics_) metrics_->record_cache_miss();
            return Result<BlockId>{HexcoreStatus::kOk, new_block};
        } catch (...) {
            // Unreachable given the precondition check above, but
            // this function must never propagate an exception --
            // report it as a status code instead of risking
            // std::terminate() if that invariant is ever broken.
            return Result<BlockId>{HexcoreStatus::kUnknownError, -1};
        }
    }

    // noexcept status-code variant of share_block. Never throws.
    HexcoreStatus try_share_block(SeqId seq_id, BlockId block_id) noexcept {
        try {
            share_block(seq_id, block_id);
            return HexcoreStatus::kOk;
        } catch (const HexcoreException& e) {
            return e.status();
        } catch (const std::invalid_argument&) {
            return HexcoreStatus::kUnknownSequence;
        } catch (...) {
            return HexcoreStatus::kUnknownError;
        }
    }

    // Throws HexcoreInvalidBlockException for an out-of-range block_id.
    int32_t refcount(BlockId block_id) const {
        if (block_id < 0 || block_id >= num_phys_blocks_) {
            throw HexcoreInvalidBlockException(
                "refcount: block_id " + std::to_string(block_id) +
                " out of range [0, " + std::to_string(num_phys_blocks_) + ")");
        }
        return refcount_[to_index(block_id)];
    }

    // noexcept status-code variant of refcount. Never throws.
    Result<int32_t> try_refcount(BlockId block_id) const noexcept {
        if (block_id < 0 || block_id >= num_phys_blocks_) {
            return Result<int32_t>{HexcoreStatus::kInvalidBlockId, -1};
        }
        return Result<int32_t>{HexcoreStatus::kOk, refcount_[to_index(block_id)]};
    }

    // Throws std::invalid_argument for an unknown seq_id -- NOT
    // std::out_of_range, unlike a naive std::unordered_map::at() call.
    // FOUND BY ADVERSARIAL TESTING: this and num_tokens() used to call
    // .at() directly, which throws std::out_of_range -- inconsistent
    // with every other method in this class (begin_sequence,
    // grow_sequence, truncate_sequence, end_sequence, share_block),
    // which all explicitly check and throw std::invalid_argument for
    // the same "unknown sequence" condition. A caller that catches
    // std::invalid_argument to handle "unknown sequence" uniformly
    // across this API would have silently missed this one -- fixed by
    // making the check (and exception type) consistent everywhere.
    const std::vector<BlockId>& blocks_for(SeqId seq_id) const {
        auto it = seq_blocks_.find(seq_id);
        if (it == seq_blocks_.end()) {
            throw std::invalid_argument("blocks_for: unknown sequence " + std::to_string(seq_id));
        }
        return it->second;
    }

    // Throws std::invalid_argument for an unknown seq_id (see blocks_for's
    // comment above -- same fix, same reasoning).
    int32_t num_tokens(SeqId seq_id) const {
        auto it = seq_num_tokens_.find(seq_id);
        if (it == seq_num_tokens_.end()) {
            throw std::invalid_argument("num_tokens: unknown sequence " + std::to_string(seq_id));
        }
        return it->second;
    }

    // Produces the flattened, GPU-upload-ready block table for a given
    // ordered list of sequences (the order becomes seq_idx on device,
    // e.g. the batch order used by the scheduler for this step).
    DeviceBlockTable export_block_table(const std::vector<SeqId>& seqs) const {
        int32_t max_blocks = 0;
        for (SeqId s : seqs) {
            max_blocks = std::max(max_blocks, static_cast<int32_t>(blocks_for(s).size()));
        }
        DeviceBlockTable table;
        table.num_seqs = static_cast<int32_t>(seqs.size());
        table.max_logical_blocks_per_seq = max_blocks;
        table.block_ids.assign(static_cast<size_t>(seqs.size()) * max_blocks, -1); // -1 = unused slot
        table.seq_num_tokens.resize(seqs.size());
        for (size_t si = 0; si < seqs.size(); ++si) {
            const auto& blocks = blocks_for(seqs[si]);
            for (size_t bi = 0; bi < blocks.size(); ++bi) {
                table.block_ids[si * max_blocks + bi] = blocks[bi];
            }
            table.seq_num_tokens[si] = num_tokens(seqs[si]);
        }
        return table;
    }

private:
    /// Single, centralized conversion from a validated BlockId to a
    /// std::vector index. This is the ONLY place in this class that
    /// performs the signed(BlockId)->unsigned(size_t) conversion --
    /// every refcount_[...] access below goes through this instead of
    /// a bare cast at each call site, for two reasons:
    ///   1. Under strict warning flags (-Wsign-conversion), this
    ///      confines the (deliberate, documented -- see BlockId's own
    ///      comment above) sign conversion to one reviewed line
    ///      instead of ~7 scattered static_cast<size_t>(...) sites.
    ///   2. The assert() below is a real safety improvement, not just
    ///      warning suppression: in debug builds, calling this with
    ///      the -1 "invalid/unused" sentinel (or any other negative
    ///      value) now fails loudly at the exact call site, rather
    ///      than wrapping around to a huge size_t and either
    ///      segfaulting or reading unrelated memory inside
    ///      refcount_'s buffer.
    /// Every existing call site already only reaches these lines with
    /// a validated, non-negative id (allocate_block returns a
    /// freshly-popped id from free_blocks_, which is never negative;
    /// release_block/share_block/refcount/try_refcount all operate on
    /// ids the caller obtained from a prior successful allocate_block
    /// call) -- this helper makes that invariant explicit and checked
    /// rather than merely assumed.
    [[nodiscard]] static size_t to_index(BlockId id) noexcept {
        assert(id >= 0 && "to_index(): BlockId must be a validated, non-negative id, "
                           "not the -1 invalid/unused sentinel");
        return static_cast<size_t>(id);
    }

    BlockId allocate_block() {
        if (!free_blocks_.empty()) {
            BlockId b = free_blocks_.back();
            free_blocks_.pop_back();
            refcount_[to_index(b)] = 1;
            if (metrics_) metrics_->increment_active_blocks(1);
            return b;
        }
        // Only reachable with LRU eviction enabled (config_.enable_lru_eviction);
        // otherwise lru_evictable_ is always empty (release_block() never
        // populates it), so this falls straight through to the OOM
        // throw below, exactly as before this feature existed.
        if (!lru_evictable_.empty()) {
            BlockId b = lru_evictable_.back();  // LRU = back of the list (see release_block's push_front)
            lru_evictable_.pop_back();
            lru_position_.erase(b);
            refcount_[to_index(b)] = 1;
            if (metrics_) {
                metrics_->increment_active_blocks(1);
                metrics_->record_block_eviction();
            }
            return b;
        }
        // Should be unreachable in normal use (grow_sequence checks
        // num_free_blocks() before calling this, and num_free_blocks()
        // includes lru_evictable_.size()), but this is the actual
        // point where "not enough memory" becomes concrete -- throw
        // the typed OOM exception here too, as defense in depth
        // against any future caller that skips the check.
        throw HexcoreOOMException(
            "allocate_block: no free physical blocks remain (0/" +
            std::to_string(num_phys_blocks_) + " free)");
    }

    void release_block(BlockId b) {
        if (refcount_[to_index(b)] <= 0) {
            throw HexcoreInvalidBlockException(
                "release_block: double-free of block " + std::to_string(b));
        }
        if (--refcount_[to_index(b)] == 0) {
            if (metrics_) metrics_->increment_active_blocks(-1);
            if (config_.enable_lru_eviction) {
                // push_front = most-recently-used end; allocate_block()
                // reclaims from the back (least-recently-used) above.
                lru_evictable_.push_front(b);
                lru_position_[b] = lru_evictable_.begin();
            } else {
                free_blocks_.push_back(b);
            }
        }
    }

    KVCacheConfig config_;
    int32_t num_phys_blocks_;
    std::vector<BlockId> free_blocks_;
    std::vector<int32_t> refcount_;
    // LRU-evictable pool (only populated when config_.enable_lru_eviction):
    // a block with refcount 0 that hasn't been reclaimed by
    // allocate_block() yet, so it's still revivable via share_block().
    // Ordered MRU-front / LRU-back; std::list so O(1) removal from the
    // middle (revival) doesn't require scanning.
    std::list<BlockId> lru_evictable_;
    std::unordered_map<BlockId, std::list<BlockId>::iterator> lru_position_;
    std::unordered_map<SeqId, std::vector<BlockId>> seq_blocks_;
    std::unordered_map<SeqId, int32_t> seq_num_tokens_;
    MetricsCollector* metrics_ = nullptr; // not owned; may be nullptr
};

/// Result of check_available_memory(). `checked == false` means the
/// underlying platform mechanism wasn't available (e.g. non-Linux, or
/// /proc/ isn't mounted) -- this is NOT an error condition, just "this
/// safety net doesn't apply here"; callers should treat it the same
/// as if they'd never called this function at all.
struct MemoryAvailabilityCheck {
    bool checked = false;
    size_t available_bytes = 0;
    /// "cgroup_v2" | "cgroup_v1" | "proc_meminfo" | "unavailable"
    std::string source;
};

/// Best-effort estimate of currently available memory for THIS
/// process to actually use, checking in order of preference (most
/// specific to a containerized deployment first, since that's the
/// realistic production scenario this exists for):
///   1. cgroup v2 (/sys/fs/cgroup/memory.max minus memory.current) --
///      the tightest, most accurate bound in a modern container.
///   2. cgroup v1 (/sys/fs/cgroup/memory/memory.limit_in_bytes minus
///      memory.usage_in_bytes) -- same idea, older cgroup API. A
///      "no limit set" sentinel (the kernel reports a huge
///      near-SIZE_MAX value when no cgroup memory limit is
///      configured) is treated as "not a real limit," falling
///      through to the next check rather than reporting a
///      meaningless multi-exabyte "available" figure.
///   3. /proc/meminfo's MemAvailable -- system-wide, less precise
///      under an unlimited-cgroup container (doesn't know about
///      other processes' future allocations) but still meaningful,
///      and always present on Linux.
///
/// Returns checked=false (not a thrown exception) if none of the
/// above are readable -- this function is diagnostic/advisory, never
/// itself a source of failure.
inline MemoryAvailabilityCheck check_available_memory() {
    constexpr int kDecimalBase = 10;
    // --- 1. cgroup v2 ---
    {
        std::ifstream max_f("/sys/fs/cgroup/memory.max");
        std::ifstream cur_f("/sys/fs/cgroup/memory.current");
        if (max_f && cur_f) {
            std::string max_s;
            max_f >> max_s;
            uint64_t cur = 0;
            cur_f >> cur;
            if (max_s != "max") {  // "max" is cgroup v2's literal "no limit" sentinel
                uint64_t max_bytes = std::strtoull(max_s.c_str(), nullptr, kDecimalBase);
                if (max_bytes > cur) {
                    return {true, static_cast<size_t>(max_bytes - cur), "cgroup_v2"};
                }
            }
        }
    }
    // --- 2. cgroup v1 ---
    {
        std::ifstream limit_f("/sys/fs/cgroup/memory/memory.limit_in_bytes");
        std::ifstream usage_f("/sys/fs/cgroup/memory/memory.usage_in_bytes");
        if (limit_f && usage_f) {
            uint64_t limit = 0, usage = 0;
            limit_f >> limit;
            usage_f >> usage;
            // cgroup v1's "unlimited" sentinel is a huge value close
            // to the architecture's max page-aligned counter (commonly
            // ~9223372036854771712 on x86_64) -- anything above a
            // generous 1 PiB threshold is treated as "no real limit."
            constexpr uint64_t kNoLimitThreshold = 1ULL << 50;  // 1 PiB
            if (limit > usage && limit < kNoLimitThreshold) {
                return {true, static_cast<size_t>(limit - usage), "cgroup_v1"};
            }
        }
    }
    // --- 3. /proc/meminfo MemAvailable ---
    {
        std::ifstream meminfo("/proc/meminfo");
        std::string line;
        constexpr std::string_view kMemAvailablePrefix = "MemAvailable:";
        constexpr uint64_t kBytesPerKB = 1024;
        while (std::getline(meminfo, line)) {
            if (line.rfind(kMemAvailablePrefix, 0) == 0) {
                // substr(), not pointer arithmetic on c_str(): avoids
                // cppcoreguidelines-pro-bounds-pointer-arithmetic, and
                // ties the skip-length directly to kMemAvailablePrefix's
                // own size instead of a separately-maintained literal.
                uint64_t kb = std::strtoull(line.substr(kMemAvailablePrefix.size()).c_str(), nullptr, kDecimalBase);
                return {true, static_cast<size_t>(kb) * kBytesPerKB, "proc_meminfo"};
            }
        }
    }
    return {false, 0, "unavailable"};
}

/// Pure estimate of PagedKVCache's own bookkeeping memory for a given
/// num_phys_blocks -- refcount_ and free_blocks_ (each
/// std::vector<int32_t>, 4 bytes/element) plus a small constant for
/// other fixed-size members. Deliberately does NOT include the
/// caller's real KV-data storage (that buffer is owned and sized by
/// the caller -- see this file's header comment), so this is a lower
/// bound on total memory need, not the whole picture.
constexpr size_t estimated_bookkeeping_bytes(int32_t num_phys_blocks) noexcept {
    constexpr size_t kBytesPerBlockBookkeeping = 8;  // refcount_ + free_blocks_, 4 bytes each
    constexpr size_t kFixedOverheadBytes = 256;       // seq_blocks_ map header, other members
    return static_cast<size_t>(num_phys_blocks) * kBytesPerBlockBookkeeping + kFixedOverheadBytes;
}

/// Default value of verify_safe_to_allocate()'s safety_margin
/// parameter: refuse if a request's estimated bookkeeping would use
/// more than 80% of currently available memory, leaving headroom for
/// the real KV-data buffer the caller will also need on top of this
/// allocator's own bookkeeping.
constexpr double kDefaultSafetyMargin = 0.8;

/// Optional pre-flight check a caller can run BEFORE constructing a
/// PagedKVCache, specifically to mitigate the OOM-killer danger zone
/// documented on PagedKVCache's own constructor and in
/// ADVERSARIAL_TESTING_REPORT.md's "Session 3": a num_phys_blocks
/// request that's large-but-not-absurd relative to real available
/// memory can let Linux's memory overcommit grant the initial
/// allocation, then SIGKILL the whole process during
/// zero-initialization -- bypassing C++ exception handling entirely.
/// This function converts that silent-SIGKILL failure mode into an
/// early, clean, catchable HexcoreOOMException instead, for callers
/// who opt in.
///
/// NOT called automatically by PagedKVCache's constructor (that
/// constructor's signature and behavior are deliberately unchanged --
/// see VERSIONING.md on what counts as a breaking API change). Purely
/// additive: existing callers who never call this see zero behavior
/// change.
///
/// @param num_phys_blocks   The value about to be passed to PagedKVCache's constructor.
/// @param safety_margin     Only proceed if estimated_bookkeeping_bytes(num_phys_blocks)
///                          is under this fraction of currently available memory
///                          (default 0.8 = refuse if the request would use more than
///                          80% of what's currently available, leaving headroom for
///                          the real KV-data buffer the caller will also need).
/// @throws HexcoreOOMException if the estimated requirement exceeds the safety margin.
/// @note If available memory can't be determined on this platform (see
///       check_available_memory()), this function does nothing and returns normally --
///       absence of this safety net is not itself an error condition.
inline void verify_safe_to_allocate(int32_t num_phys_blocks, double safety_margin = kDefaultSafetyMargin) {
    const auto mem = check_available_memory();
    if (!mem.checked) {
        return;  // No platform mechanism available; not this function's failure to report.
    }
    const size_t needed = estimated_bookkeeping_bytes(num_phys_blocks);
    const size_t budget = static_cast<size_t>(static_cast<double>(mem.available_bytes) * safety_margin);
    if (needed > budget) {
        constexpr int kPercentMultiplier = 100;
        throw HexcoreOOMException(
            "verify_safe_to_allocate: num_phys_blocks=" + std::to_string(num_phys_blocks) +
            " needs an estimated " + std::to_string(needed) +
            " bytes of allocator bookkeeping alone, exceeding " +
            std::to_string(static_cast<int>(safety_margin * kPercentMultiplier)) + "% of the " +
            std::to_string(mem.available_bytes) + " bytes currently available (source: " +
            mem.source + "). Refusing to proceed rather than risk the OOM-killer danger zone "
            "documented in ADVERSARIAL_TESTING_REPORT.md's Session 3 -- a SIGKILL during "
            "PagedKVCache's constructor would bypass this exception entirely.");
    }
}

} // namespace hexcore::host

// -----------------------------------------------------------------------
// INTEGRATION NOTE (do this on a machine with the CUDA toolkit installed
// -- not possible to verify in this sandbox, which has no nvcc/GPU):
//
//   hexcore::host::PagedKVCache cache(config, num_phys_blocks);
//   uint8_t* d_arena;
//   cudaMalloc(&d_arena, config.bytes_per_block() * num_phys_blocks);
//
//   // Every step:
//   auto table = cache.export_block_table(active_seq_ids);
//   int32_t* d_block_ids; int32_t* d_seq_num_tokens;
//   cudaMalloc(&d_block_ids, table.block_ids.size() * sizeof(int32_t));
//   cudaMalloc(&d_seq_num_tokens, table.seq_num_tokens.size() * sizeof(int32_t));
//   cudaMemcpyAsync(d_block_ids, table.block_ids.data(), ..., stream);
//   cudaMemcpyAsync(d_seq_num_tokens, table.seq_num_tokens.data(), ..., stream);
//
//   hexcore::cuda::DeviceBlockTable device_table{
//       d_block_ids, d_seq_num_tokens, table.max_logical_blocks_per_seq};
//   // ... plug device_table into PagedAttentionCommonParams::block_table
// -----------------------------------------------------------------------
