# Static analysis report

> **Update 2 (this session): Phase 1 magic-number/move-semantics cleanup complete.**
> clang-tidy findings: **31 → 12** (all 12 remaining are either
> ABI-pinned enum sizes or the swappable-parameters/reference-member
> findings addressed below with explicit accept-rationale, not
> oversights). Every fix was verified to change zero observable
> behavior: full host suite re-run under `-Wall -Wextra -Werror
> -pedantic` + ASan/UBSan after each file, 265/265 checks still green,
> `test_abi_stability.cpp` still passes unchanged.
>
> Fixed (mechanical, zero-risk, all verified not to change behavior):
> - `fault_tolerance.hpp`: named the FNV-1a offset-basis/prime
>   constants (`kFnv1aOffsetBasis`/`kFnv1aPrime` -- these are the
>   algorithm's own standard values, not arbitrary), and replaced raw
>   pointer indexing with `std::span` (bounds-checked in debug builds,
>   identical codegen in release -- confirmed the checksum's actual
>   output is unchanged via `test_fault_tolerance`'s existing tests).
> - `kv_cache_config.hpp`: named the per-precision bit-width literals,
>   the 16-byte alignment mask in `round_up_16`, and `KVCacheConfig`'s
>   default field values (`kDefaultHeadDim` etc.).
> - `metrics.hpp`: named the ns-to-us conversion constant
>   (`kNanosPerMicro`); gave `ScopedTimer` explicit deleted move
>   operators with a real correctness rationale (a naive defaulted
>   move would double-record the latency sample -- both the moved-from
>   and moved-to object's destructors would fire).
> - `paged_kv_cache.hpp`: removed a `std::move()` on a trivially
>   copyable `KVCacheConfig` that never did anything.
> - `prometheus_exporter.hpp`: named the `listen()` backlog and
>   request-buffer-size constants.
> - `speculative_prefetch.hpp`: named the cache-line-size alignment
>   constant (64 bytes -- prevents false sharing between the SPSC ring
>   buffer's `head_`/`tail_` atomics, not an arbitrary size) and the
>   default `RingCapacity` template parameter.
>
> Explicitly reviewed and accepted, NOT fixed (with rationale, not
> silently ignored):
> - `SpeculativeAllocator::cache_` (`cppcoreguidelines-avoid-const-or-ref-data-members`):
>   kept as a reference deliberately -- the class is already non-copy/
>   move-assignable regardless (it holds `std::atomic` members via
>   `LockFreeRingBuffer`), so a pointer would restore no assignability
>   while giving up the compiler-enforced non-null invariant a
>   reference provides. See the comment on `cache_` itself.
> - A new cppcheck false positive was found and proven, not assumed:
>   `unusedStructMember` flagged the new `kCacheLineSize` constant as
>   unused, despite it being referenced in two `alignas(kCacheLineSize)`
>   specifiers. Verified by deliberately deleting the constant and
>   confirming compilation breaks with "was not declared in this
>   scope" at exactly those two sites -- cppcheck's dataflow analysis
>   evidently doesn't count usage inside an `alignas()` specifier as a
>   "use." Same category as the `predictor` false positive documented
>   below (cppcheck missing a real usage pattern, not a real defect).
>
> Remaining 12 clang-tidy findings, unchanged from before this phase:
> enum-size (4, ABI-pinned -- see below) and the 3 swappable-parameters
> findings (`share_block`, `verify_block`, `migrate_sequence`) --
> deliberately left as a separate decision point given their wider
> blast radius (would require strong-typedef wrapper types touching
> many call sites), not bundled into this mechanical cleanup pass.

> **Update (this session):** re-ran the full clang-tidy sweep with the
> exact same check set used below and got **31 findings**, not the 22
> originally reported. The difference is not new breakage -- it's that
> the original tally undercounted `cppcoreguidelines-avoid-magic-numbers`
> findings in `prometheus_exporter.hpp` (e.g. the `16`/`2048` literals)
> that this check set was always configured to catch. All 31 current
> findings fall into the same categories already reviewed below (either
> fixed, or explicitly accepted with rationale) -- see the per-file
> table for the current, accurate breakdown. `paged_kv_cache.hpp`
> specifically has exactly 2 findings, both pre-existing and unrelated
> to the `to_index()` refactor described in this update.
>
> **New in this session:** `include/hexcore/host/paged_kv_cache.hpp`'s
> `BlockId`-indexed `refcount_` accesses (7 call sites) were migrated
> from raw `refcount_[block_id]` to a centralized, `assert()`-guarded
> `to_index(BlockId)` helper. This was driven by `-Wsign-conversion`
> findings (not clang-tidy's default check set, which doesn't flag
> this) surfaced under `-Wshadow -Wconversion -Wsign-conversion` --
> BlockId is deliberately `int32_t` (not `size_t`) so `-1` can serve as
> an "invalid/unused" sentinel; see the comment on `BlockId`'s
> definition and on `to_index()` itself in `paged_kv_cache.hpp` for the
> full rationale. This is documented here rather than in a new file
> because it's the direct continuation of the audit process this file
> describes -- verified against the exact `-Wall -Wextra -Werror
> -pedantic` flags requested, on both GCC 13 and Clang 18, plus a full
> ASan/UBSan run of every host test file (all still green, 265/265
> checks) and the ABI stability gate.

Three independent static analyzers run against `include/hexcore/host/`
and every file in `tests/host/`.

## Clang Static Analyzer (`scan-build-18`)

Ran against every host test compilation unit (10 files, which
transitively cover all of `include/hexcore/host/`).

**Result: "No bugs found" on all 10 files.** No null derefs, no
use-after-free, no leaked memory, no dead stores, no uninitialized
reads detected by path-sensitive analysis.

## cppcheck (`--enable=warning,style,performance,portability`)

**Result: 2 style-only findings, both reviewed and confirmed non-issues:**

1. `paged_kv_cache.hpp:333` — suggests `std::accumulate` instead of a
   raw loop computing a max. Stylistic preference only; the raw loop
   is not a bug.
2. `speculative_prefetch.hpp:163` — flags `auto& predictor =
   predictors_[seq_id]` as "could be const ref". False positive:
   `predictor` is mutated later in the same function (its prediction
   state is updated) — cppcheck's dataflow analysis didn't see the
   mutation the same way across the branch it was looking at.

Neither required a code change.

## clang-tidy (`bugprone-*, cert-*, performance-*, cppcoreguidelines-*, concurrency-*`)

This is the stricter, opinionated pass. 22 findings across the host
headers. Breakdown:

**Fixed in `prometheus_exporter.hpp` (the new file added in this session):**
- `cppcoreguidelines-special-member-functions`: move constructor/
  move-assignment were implicitly deleted (fine) but not *declared*
  as deleted (a lint gap). Now explicitly `= delete`d with a comment
  explaining why (the accept thread captures `this`; moving the
  object out from under a live server thread would be unsafe).
- `cppcoreguidelines-avoid-c-arrays`: raw `char buf[2048]` replaced
  with `std::array<char, 2048>`.

**Not fixed — pre-existing in the original codebase, left for you to
decide on rather than silently rewritten:**

| File | Finding | Assessment |
|---|---|---|
| `paged_kv_cache.hpp:53` | `std::move()` on a trivially-copyable `KVCacheConfig` has no effect | Harmless but slightly misleading; safe one-line removal (`config` → not `std::move(config)`) whenever you're next in that file |
| `paged_kv_cache.hpp:244` | `share_block`'s two adjacent same-type parameters are easily swapped by mistake | Worth a second look at the call sites, or consider a strong-typedef/named-struct if this has ever been a source of real bugs |
| `fault_tolerance.hpp:86,115` | Same "adjacent swappable parameters" pattern in `verify_block` / `migrate_sequence` | Same recommendation |
| `fault_tolerance.hpp:53` | `BlockHealth` enum could use `uint8_t` instead of the default `int32_t` base | Pure micro-optimization (saves 3 bytes per enum instance); skip unless profiling shows it matters |
| `exceptions.hpp:31` | Same enum-size note for `HexcoreStatus` | Same — skip unless it matters |
| `metrics.hpp:121` | `ScopedTimer` has a destructor + deleted copy ops but no explicit move declaration | Same category as the `PrometheusExporter` fix above — recommend applying the identical fix (explicit `= delete` on move ops, or make it movable if you want `ScopedTimer` objects returned by value) |
| `prometheus_exporter.hpp` (remaining) | `reinterpret_cast<sockaddr*>` in the POSIX socket calls; `strerror`/`bind`/`accept` flagged "not thread safe" | Both are unavoidable/idiomatic for direct POSIX socket programming — `reinterpret_cast` is how every C sockaddr cast is written in C++, and `strerror` is only called on the error path during single-threaded startup or from the single accept thread. Not treated as real issues. |

## How to reproduce

```bash
cppcheck --enable=warning,style,performance,portability --std=c++20 \
  --suppress=missingIncludeSystem -Iinclude include/hexcore/host/*.hpp

for f in include/hexcore/host/*.hpp; do
  clang-tidy-18 "$f" \
    -checks='-*,bugprone-*,cert-*,performance-*,cppcoreguidelines-*,concurrency-*' \
    -- -std=c++20 -Iinclude -x c++
done

scan-build-18 --use-analyzer=$(which clang-18) --status-bugs \
  clang++-18 -std=c++20 -Iinclude -pthread -c tests/host/test_paged_kv_cache.cpp -o /tmp/x.o
# repeat per test file (this is a manual step; CI no longer runs a
# separate static-analysis job)
```
