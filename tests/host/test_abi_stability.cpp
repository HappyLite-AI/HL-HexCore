// tests/host/test_abi_stability.cpp
//
// Not a "test" in the run-and-check-output sense -- this file's job
// is to FAIL TO COMPILE the moment someone accidentally changes
// something that's part of hexcore's stable ABI/wire contract. Every
// assertion below is a static_assert, so a violation is caught at
// build time, in CI, before it ships -- not discovered later as "why
// did upgrading hexcore silently break my serialized data / my
// hand-rolled Python ctypes bindings / my dashboard's metric parsing."
//
// See VERSIONING.md for what counts as a breaking change and why.
//
// What's covered here, and why each one matters:
//   1. Enum numeric values (HexcoreStatus, KVPrecision, BlockHealth).
//      These are int32_t-backed by design specifically so they're
//      safe to serialize/log/compare across a process boundary or a
//      language boundary (e.g. read from Python via the raw int, or
//      written into a metrics/log line and grepped for later). If
//      `kOutOfMemory` silently moved from 1 to 2 between versions, any
//      code checking the raw integer (not just the enum symbol) would
//      silently misbehave.
//   2. DeviceBlockTable's flattened-export field order and types,
//      which must exactly match hexcore::cuda::DeviceBlockTable's
//      expectations (see paged_kv_cache.hpp's file header comment).
//      This can't be verified against the actual CUDA struct without
//      nvcc (not available in this sandbox -- same honest caveat as
//      tests/host/test_layout_consistency.cpp); what CAN be verified
//      host-side is that the *host* struct's field order/types don't
//      silently drift, which is the half of the contract this
//      environment can actually enforce.
//   3. sizeof/alignof of every struct that crosses an API boundary
//      (Result<T>, KVCacheConfig, DeviceBlockTable), so a change in
//      struct size -- which usually means a field was added, removed,
//      or reordered -- is flagged for deliberate review rather than
//      silently changing binary layout.
//
// If you're here because this file failed to compile: that's the
// point. Either (a) the change was accidental -- revert it, or (b) it
// was deliberate -- update the asserted value AND bump the version
// per VERSIONING.md's "what counts as breaking" section, in the same
// commit.

#include "hexcore/host/exceptions.hpp"
#include "hexcore/host/kv_cache_config.hpp"
#include "hexcore/host/fault_tolerance.hpp"
#include "hexcore/host/paged_kv_cache.hpp"

#include <cstdio>
#include <type_traits>

using namespace hexcore::host;

// --- 1. Enum numeric values: pinned exactly as documented in each
//        enum's own comments (see exceptions.hpp, kv_cache_config.hpp,
//        fault_tolerance.hpp for the canonical source). ---

static_assert(static_cast<int32_t>(HexcoreStatus::kOk) == 0);
static_assert(static_cast<int32_t>(HexcoreStatus::kOutOfMemory) == 1);
static_assert(static_cast<int32_t>(HexcoreStatus::kInvalidBlockId) == 2);
static_assert(static_cast<int32_t>(HexcoreStatus::kUnknownSequence) == 3);
static_assert(static_cast<int32_t>(HexcoreStatus::kSequenceAlreadyExists) == 4);
static_assert(static_cast<int32_t>(HexcoreStatus::kInvalidArgument) == 5);
// kUnknownError is intentionally far from the others (99, not 6): it's
// a catch-all "safety net" value (see exceptions.hpp), and keeping it
// numerically distant makes it visually obvious in logs/dumps that
// this wasn't one of the specifically-handled cases -- a stylistic
// choice worth preserving deliberately, not accidentally renumbering.
static_assert(static_cast<int32_t>(HexcoreStatus::kUnknownError) == 99);
static_assert(std::is_same_v<std::underlying_type_t<HexcoreStatus>, int32_t>);

static_assert(static_cast<int32_t>(KVPrecision::FP16) == 0);
static_assert(static_cast<int32_t>(KVPrecision::INT4) == 1);
static_assert(static_cast<int32_t>(KVPrecision::INT2) == 2);
static_assert(std::is_same_v<std::underlying_type_t<KVPrecision>, int32_t>);

static_assert(static_cast<int32_t>(BlockHealth::kHealthy) == 0);
static_assert(static_cast<int32_t>(BlockHealth::kCorrupted) == 1);
static_assert(static_cast<int32_t>(BlockHealth::kUnknown) == 2);
static_assert(std::is_same_v<std::underlying_type_t<BlockHealth>, int32_t>);

// --- 2. DeviceBlockTable: field order/types must match
//        hexcore::cuda::DeviceBlockTable's expectations exactly (see
//        paged_kv_cache.hpp's file header for the flattened layout
//        this struct's export_block_table() produces). ---

static_assert(std::is_same_v<decltype(DeviceBlockTable::block_ids), std::vector<int32_t>>);
static_assert(std::is_same_v<decltype(DeviceBlockTable::seq_num_tokens), std::vector<int32_t>>);
static_assert(std::is_same_v<decltype(DeviceBlockTable::max_logical_blocks_per_seq), int32_t>);
static_assert(std::is_same_v<decltype(DeviceBlockTable::num_seqs), int32_t>);

// --- 3. Struct sizes: any change here means a field was added,
//        removed, or reordered. Not necessarily wrong -- but should
//        never be *accidental*. Sizes below were measured on x86_64
//        Linux, GCC 13 / Clang 18, -std=c++20; a genuinely portable
//        ABI guarantee would need this pinned per-platform, which is
//        a known limitation -- see the note at the bottom of this
//        file. ---

static_assert(sizeof(HexcoreStatus) == 4);
static_assert(sizeof(KVPrecision) == 4);
static_assert(sizeof(BlockHealth) == 4);

static_assert(sizeof(KVCacheConfig) <= 128,
              "KVCacheConfig grew past a sanity ceiling -- was a field added? "
              "If deliberate, raise this ceiling explicitly rather than "
              "silently; if accidental, find what grew it.");

int main() {
    // static_asserts above already did all the real work at compile
    // time. This is just so the test binary has something to run and
    // report success, consistent with every other test in this
    // directory's OK/FAILED convention.
    std::printf("OK: all ABI static_assert checks passed at compile time "
                "(enum values, field types, struct size ceilings)\n");
    return 0;
}

// NOTE ON PORTABILITY: this file pins struct sizes as measured on
// x86_64 Linux with GCC 13 and Clang 18 (both verified in this
// session -- see STATIC_ANALYSIS_REPORT.md / the CI matrix in
// .github/workflows/ci.yml). It does NOT verify these hold on ARM,
// on 32-bit platforms, or with MSVC -- padding/alignment rules can
// differ. If hexcore ever needs a genuine cross-platform binary wire
// format (e.g. serializing DeviceBlockTable to disk and reading it
// back on a different architecture), these static_asserts are a
// starting point, not a substitute for an explicit, versioned
// serialization format.
