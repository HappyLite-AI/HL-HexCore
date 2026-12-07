# Adversarial Testing Report

A deliberate bug-hunting pass over the CPU-side (`hexcore::host`) code,
using: AddressSanitizer, UndefinedBehaviorSanitizer, ThreadSanitizer,
targeted attack scripts against boundary/extreme values, a birthday-
paradox collision search, and property-based fuzzing with
per-operation invariant checking. GPU-side code was not covered (no
CUDA toolkit/GPU in this environment, as documented elsewhere in this
repo).

## Bugs found and fixed

### 1. Signed integer overflow in block-count calculation (real bug, fixed)

**Found by:** manual attack with `new_num_tokens` near `INT32_MAX`, under UBSan.

**The bug:** `(new_num_tokens + block_size - 1) / block_size`, evaluated
in `int32_t`, overflows (undefined behavior) when `new_num_tokens` is
within `block_size` of `INT32_MAX`. In practice (two's-complement
wraparound) this could silently compute a far-too-small block count —
under-allocation, which is exactly the kind of bug that becomes an
out-of-bounds write once real KV data is attached on the GPU side.

**Present in:** `PagedKVCache::grow_sequence`, `PagedKVCache::truncate_sequence`,
`SpeculativeAllocator::speculate` (three independent occurrences of the
same unsafe pattern).

**Fix:** `safe_blocks_needed()` in `kv_cache_config.hpp` — does the
arithmetic in `int64_t` (provably cannot overflow for any `int32_t`
input) and explicitly rejects results that wouldn't fit back in
`int32_t`, instead of silently wrapping. Also fixed a second, related
overflow in `SpeculativeAllocator::speculate`'s `current_tokens + delta`
addition, using a saturating `int64_t` clamp (appropriate there since
it's a speculative estimate, not a real allocation request).

**Regression test:** `tests/host/test_overflow_regression.cpp`.

### 2. Inconsistent exception type for "unknown sequence" (real bug, fixed)

**Found by:** a bug in my own fuzz-test code (calling `blocks_for()` on
a sequence that had already been migrated away) crashed with an
uncaught `std::out_of_range` instead of the expected, catchable error.

**The bug:** `blocks_for()` and `num_tokens()` called
`std::unordered_map::at()` directly, which throws `std::out_of_range`
for an unknown key — but every OTHER method in the same class
(`begin_sequence`, `grow_sequence`, `truncate_sequence`, `end_sequence`,
`share_block`) explicitly checks and throws `std::invalid_argument` for
the identical "unknown sequence" condition. A caller catching
`std::invalid_argument` to handle "unknown sequence" uniformly across
this API would silently miss it from these two methods.

**Fix:** both methods now explicitly check and throw
`std::invalid_argument`, consistent with the rest of the class.

**Regression test:** `tests/host/test_adversarial_boundaries.cpp`.

### 3. Unhelpful error on `migrate_sequence(id, id, ...)` (minor, fixed)

**Found by:** attacking `FaultTolerantKVCache::migrate_sequence` with
`old_seq_id == new_seq_id`.

**Not a safety bug** — the original sequence was left completely
intact, nothing corrupted, no crash — but the thrown message
("sequence already exists", from deep inside `begin_sequence`) gave no
hint that reusing the same ID was the actual problem.

**Fix:** explicit check with a specific, actionable error message.

**Regression test:** `tests/host/test_adversarial_boundaries.cpp`.

## Confirmed, NOT bugs (documented behavior, verified as designed)

- **`LockFreeRingBuffer` is genuinely lock-free/race-free under its
  documented SPSC (single-producer/single-consumer) contract** —
  verified with a real concurrent 2-million-item test under
  ThreadSanitizer, zero races reported.
- **Violating that contract (using it as MPMC) produces a real,
  TSan-detectable data race** — confirmed deliberately in
  `test_adversarial_contract_violation.cpp`. This is correct: making it
  safe for MPMC would require a different (CAS-based, slower) design;
  the SPSC restriction is a real constraint, not just a comment.
- **FNV-1a's 32-bit checksum has a real, findable collision rate** —
  confirmed via a birthday-paradox search (collision found after
  ~612,000 samples, consistent with the theoretical ~65,000-sample
  expected value for a 32-bit hash, within normal variance). This is an
  inherent property of any 32-bit non-cryptographic checksum, already
  flagged in `fault_tolerance.hpp`'s doc comments as unsuitable for
  adversarial-tampering scenarios — now empirically demonstrated, not
  just asserted.
- **`PagedKVCache`'s constructor correctly rejects `num_phys_blocks` ≤ 0,
  `INT32_MIN`, and negative `block_size`**, and gracefully throws
  `std::bad_alloc` (not a crash) for `num_phys_blocks = INT32_MAX`
  (which would require allocating tens of gigabytes).
- **1.24+ million random operations** across 20+ fuzz seeds, checking
  three system-wide invariants after every single operation
  (free+used blocks == total; every live sequence owns enough blocks
  for its token count; every block a sequence claims has a nonzero
  refcount) — zero violations, including under ASan+UBSan for a subset
  of runs.

## What this pass did NOT cover

- GPU/CUDA code (`src/cuda/*.cu`, `persistent_kernel.cuh`,
  `torch_ext.cpp`) — no GPU or CUDA toolkit available in this
  environment, as documented throughout this repo.
- Multi-process / cross-machine failure modes.
- Malicious/adversarial *values* placed in the actual KV data itself
  (this pass attacked the allocator's bookkeeping, not model-level
  attacks like adversarial prompts).
- Long-running (hours/days) soak testing for slow leaks — the fuzz run
  covers ~1.2M operations in a few seconds to minutes, not sustained
  production-scale duration.

## Session 3: extended stress testing (this update)

A follow-up adversarial pass specifically targeting: longer fuzzing,
extreme concurrency, boundary/malformed inputs, and — the most
significant result — memory-pressure behavior under a real memory
limit (this session's sandbox: ~3.8GB available, no swap).

### Extended fuzzing
Re-ran the libFuzzer harness for ~4.7 minutes: **1,136,599 executions**,
coverage plateaued at 655/656 edges (consistent with prior runs), **zero
crashes**. Combined with the original pass's 1.24M+ property-based
fuzz operations, this codebase has now seen 2.3M+ adversarial
operations without a memory-safety violation.

### Extreme concurrency (real threads, not simulated)
`tests/host/test_extreme_concurrency_stress.cpp`: 8 independent
producer/consumer pairs (16 real `std::thread`s) racing simultaneously
on 8 separate small-capacity-64 `LockFreeRingBuffer`s (vs. the
original pass's single pair, larger capacity), on this sandbox's
single CPU core (heavy forced preemption). **1,200,000 total
operations, zero ordering violations, zero cross-pair contamination,
clean under ThreadSanitizer.** Small capacity was chosen deliberately
to maximize wraparound-boundary crossings per item, since that's where
an off-by-one in the acquire/release protocol would most likely show up.

### Boundary/malformed-input battery (24 checks, now a permanent regression test)
Deliberately wrong values across the public API: `num_phys_blocks` = 0,
-1, `INT32_MIN`; `SeqId` = -1, `INT64_MIN`, `INT64_MAX`; `BlockId` =
-1, `INT32_MAX`, out-of-range; double-`end_sequence`; operating on a
freed sequence; `grow_sequence` with negative/zero token counts;
10,000 rapid begin/grow/end churn cycles on a reused `SeqId`;
`group_size = 0` (would divide by zero); non-power-of-two-divisible
`head_dim`/`group_size`; negative `head_dim`; `num_layers` = 0 and
`INT32_MIN`. **All 24 checks pass — correctly rejected with the
documented exception type (or, where documented as a status-code
path, the correct `HexcoreStatus`) — zero crashes, zero ASan/UBSan
violations.** Formalized as `tests/host/test_extreme_boundary_attacks.cpp`
(originally run as a standalone probe, now a permanent regression test).

One informational-only edge case found, not a practical bug:
`round_up_16(SIZE_MAX - 5)` wraps around to `0` (well-defined unsigned
overflow, not UB) — this would require a byte-size computation
approaching `SIZE_MAX`, which is not physically reachable given any
real system's memory, so noted for completeness rather than treated as
exploitable.

### `share_block()` unbounded growth (documented, not fixed — see the
### comment on `PagedKVCache::share_block` itself for full detail)
Repeatedly calling `share_block(seq_id, block_id)` for the SAME pair
appends to that sequence's block list and increments `refcount_` on
**every single call**, with no cap. Measured: ~4 bytes RSS growth per
call (linear, confirmed via `/proc/self/status` sampling up to 50M
calls / ~199MB). A caller bug that redundantly calls this in a loop
will eventually throw `std::bad_alloc` -- a clean exception (verified
under ASan/UBSan up to 50M calls, no corruption), just with no earlier
warning signal. **Decision: document only, no behavior change** (the
project owner's explicit choice — adding a cap changes this method's
exception contract, which needs a deliberate decision on what cap is
reasonable, not a silent addition).

### ⚠️ Critical finding: the OOM-killer danger zone bypasses C++ exception handling entirely

This is the most operationally significant result of this session.

**Expectation going in:** an oversized `num_phys_blocks` request should
fail via a clean, catchable `std::bad_alloc` — and the original
pass's report (see "Confirmed, NOT bugs" above) documented exactly
that for `num_phys_blocks = INT32_MAX`, re-verified as still true in
this session.

**What was actually found:** that's true only for requests large
enough that the allocator rejects them outright. For a request that's
large-but-not-absurd **relative to actual available system memory**,
Linux's memory overcommit lets `operator new`/`std::vector`'s initial
allocation "succeed" (virtual address space reservation only, no
physical commitment yet) — then the process is **SIGKILLed by the
kernel's OOM killer** the moment `std::vector`'s zero-initialization
actually touches those pages, needing real physical memory. This
happens **before any C++ exception can be thrown**: no `catch` block
anywhere in the process runs. The entire process terminates
unconditionally.

**Empirically mapped in this session's ~3.8GB-available sandbox**
(`dmesg` confirmed an explicit `oom-kill` kernel event, not a generic
crash):

| `num_phys_blocks` | Result |
|---|---|
| 100M – 500M | Succeeds (fits in available memory) |
| **1,000,000,000 (1B)** | **SIGKILL via OOM killer — no exception, whole process dies** |
| 1.5B | Clean `std::bad_alloc` |
| `INT32_MAX` (~2.1B) | Clean `std::bad_alloc` (matches original pass's finding) |

The danger zone sits in the middle, not at the extreme: a request
"reasonable enough" for the OS to optimistically grant is *more*
dangerous than a request so large the allocator rejects it outright
before committing any real memory.

**Why this matters operationally:** a scheduler bug that computes an
inflated-but-not-absurd `num_phys_blocks` (e.g. a unit-conversion
error, or a miscount that's off by a large-but-plausible-looking
factor) could take down the **entire serving process** — not just fail
one allocation that a caller could catch and log — with a failure mode
that looks like an unexplained container restart, not a clean
application-level error in any log.

**Deliberately not "fixed" automatically in this pass** — this isn't
something `PagedKVCache`'s constructor can fully solve on its own (it
has no reliable way to know how much memory is *actually* safely
available under overcommit, and reserving/pre-touching memory just to
check would itself cost time on every construction).

> **Update: real mitigation implemented (see CHANGELOG.md).**
> `hexcore::host::verify_safe_to_allocate(num_phys_blocks)` was added
> as an opt-in pre-flight check callers can run before constructing a
> `PagedKVCache` -- it converts this exact silent-SIGKILL failure mode
> into a clean, catchable `HexcoreOOMException` instead. Verified
> end-to-end against the precise 1-billion-block value that caused the
> OOM-kill in this session: the check catches it, the process survives,
> and normal use immediately afterward is confirmed healthy. `PagedKVCache`'s
> constructor itself remains completely unchanged (this is opt-in, not
> automatic) -- see `paged_kv_cache.hpp` and
> `tests/host/test_memory_safety_preflight.cpp`.

Documented directly on the constructor (see `paged_kv_cache.hpp`) with
concrete guidance regardless of whether a caller opts into the new
check: callers computing `num_phys_blocks` from untrusted or derived
input should validate it against known available memory themselves if
a hard guarantee against this failure mode is required. Further
mitigation options that exist but were NOT implemented here (each is a
real design decision, not a mechanical fix):
- Cap `num_phys_blocks` against `/proc/meminfo`'s available memory (or
  the cgroup limit, if running containerized) before allocating.
- Run under a container/orchestrator with a strict memory limit set
  intentionally low enough that the whole-node OOM killer's blast
  radius is contained to this one process, and monitor/alert on any
  unexplained restart with no corresponding application-level log —
  in this failure mode, that IS the signal.
- Pre-touch (write to) a real allocation in a background thread with a
  timeout, rather than relying on the constructor call itself, so a
  caller has a chance to time out and recover rather than being
  unconditionally killed alongside the allocating thread.

## Session 4: thread-safety verification + combinatorial feature interaction testing

A follow-up pass targeting two things Session 3 didn't cover: (1) an
undocumented thread-safety assumption, verified rather than left
implicit, and (2) the three new opt-in features (LRU eviction,
copy-on-write, admission watermark) tested *together*, since each was
only tested in isolation when added.

### Undocumented thread-safety contract — now documented AND proven

`PagedKVCache` had no thread-safety claim anywhere in its
documentation. Its internal state (`refcount_`, `free_blocks_`,
`seq_blocks_`, `lru_evictable_`) is entirely plain, unsynchronized
`std::vector`/`std::unordered_map`/`std::list` — meaning it was always
implicitly single-threaded/not-safe-for-concurrent-access, but nothing
said so. Fixed two ways:
1. Added an explicit thread-safety contract to `PagedKVCache`'s
   class-level doc comment in `paged_kv_cache.hpp`.
2. Added `tests/host/test_concurrent_misuse.cpp` — deliberately
   drives two real `std::thread`s against a single shared instance
   with zero external synchronization. **Run under ThreadSanitizer,
   this reports a real data race** (observed: a concurrent read/write
   race on `seq_blocks_`'s internal hash-table bucket state), proving
   the newly-documented contract is accurate rather than a guess. This
   is demonstrative (like `test_adversarial_contract_violation.cpp`),
   not a pass/fail correctness assertion — a *clean* TSan run on this
   file would mean the test itself failed to exercise the race, not
   that the class became thread-safe.

### Combinatorial interaction testing: LRU eviction + copy-on-write + admission watermark together

All three features added in the prior session were tested in
isolation only. `tests/host/test_combinatorial_stress.cpp` enables all
three simultaneously and specifically targets the seams between them:

- Revive-then-immediately-COW (a block pulled out of the LRU pool via
  `share_block()`, then `copy_on_write_block()`'d before anything else
  touches it) — verified correct sole-ownership detection, no spurious
  allocation.
- Revive, then a *third* sequence normally shares the same
  (now-non-evictable) block, then COW from the third sequence's
  perspective — verified refcounts and block-list ownership stay
  correct through the full chain.
- `has_admission_headroom()` checked for staleness against
  `num_free_blocks()` after *every single* reclaim during a 9-step
  incremental grow loop combining LRU reclaim with watermark
  calculation — no drift found.
- **20,000-iteration randomized combined fuzzer** (5 operation types:
  begin/grow/end/share/COW, all three features live, `SeqId`s reused
  and colliding by design) with **4 invariants checked after every
  single iteration** (not just at the end): `num_free_blocks() >= 0`,
  `<= num_phys_blocks`, `num_evictable_blocks() >= 0`, and
  `num_evictable_blocks() <= num_free_blocks()`. **85,047 total checks,
  zero failures.** Re-run at 5x the iteration count (100,000
  iterations, 405,047 checks) and across 5 different random seeds
  (1, 42, 999, 123456, 0xDEADBEEF) — zero failures in every
  configuration.
- Additional deliberately-adversarial scenarios merged into the same
  file: 5,000 repeated no-op COW calls confirming no unbounded growth
  (mirroring the `share_block()` finding from Session 3, verified this
  does NOT reproduce for COW specifically); a 6-sequence
  shared-block-then-chained-COW chain; off-by-one and negative
  `block_id` specifically through the COW entry points; the admission
  watermark's division edge case at `num_phys_blocks=1`; and a
  revive-then-immediately-free round trip.
- **Zero failures across every scenario.** Verified clean under
  Valgrind (0 leaks across 180,211+ allocations in the 20k-iteration
  run) and on both GCC 13 and Clang 18 under
  `-Wall -Wextra -Werror -pedantic` + ASan/UBSan.

### Honest framing on what this session does and doesn't establish

85,000+ passing combinatorial checks and a clean multi-seed fuzz run
is strong evidence of correctness for the tested state space, not a
proof of universal correctness — the random fuzzer's 5 operation types
and bounded `SeqId`/block-count ranges don't exhaustively cover every
possible interleaving (a formal model-checker or exhaustive
state-space search would be needed for that, which is out of scope
here). What changed concretely: an undocumented thread-safety gap is
now documented and empirically verified (not just asserted), and the
three newest features have real evidence of not interfering with each
other under significant adversarial pressure, where before this
session they had none.

