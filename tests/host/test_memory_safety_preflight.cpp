// tests/host/test_memory_safety_preflight.cpp
//
// Tests the opt-in verify_safe_to_allocate()/check_available_memory()
// functions added to mitigate the OOM-killer danger zone documented
// in ADVERSARIAL_TESTING_REPORT.md's "Session 3": a num_phys_blocks
// request that's large-but-not-absurd relative to real available
// memory can let Linux's overcommit grant the allocation, then
// SIGKILL the whole process during zero-initialization, bypassing
// C++ exception handling entirely.
//
// These functions are purely additive -- NOT called automatically by
// PagedKVCache's constructor (see VERSIONING.md on breaking-change
// policy) -- so this file also confirms existing constructor behavior
// (including the documented clean std::bad_alloc for a truly absurd
// request) is completely unchanged.
#include "hexcore/host/exceptions.hpp"
#include "hexcore/host/paged_kv_cache.hpp"

#include <climits>
#include <cstdio>
#include <string>

#include <sys/resource.h>

using namespace hexcore::host;

// Portable AddressSanitizer detection: GCC defines __SANITIZE_ADDRESS__
// directly; Clang only exposes this via the __has_feature() query
// mechanism (verified against clang++-18 and g++-13 directly in this
// session -- __SANITIZE_ADDRESS__ alone is NOT sufficient for Clang).
#if defined(__SANITIZE_ADDRESS__)
#define HEXCORE_TEST_ASAN_BUILD 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define HEXCORE_TEST_ASAN_BUILD 1
#endif
#endif
#ifndef HEXCORE_TEST_ASAN_BUILD
#define HEXCORE_TEST_ASAN_BUILD 0
#endif

// Same detection for ThreadSanitizer (it reserves terabytes of address space, so an
// RLIMIT_AS cap below would break it).
#if defined(__SANITIZE_THREAD__)
#define HEXCORE_TEST_TSAN_BUILD 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define HEXCORE_TEST_TSAN_BUILD 1
#endif
#endif
#ifndef HEXCORE_TEST_TSAN_BUILD
#define HEXCORE_TEST_TSAN_BUILD 0
#endif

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
    // --- check_available_memory() itself ---
    const auto mem = check_available_memory();
    // On any Linux CI/dev machine this should read successfully via at
    // least /proc/meminfo; only a truly exotic environment (no /proc)
    // would leave checked=false, so we verify the common case directly
    // but don't hard-fail the whole test file over an unusual platform.
    check(mem.checked, "check_available_memory() should succeed on Linux (source=" + mem.source + ")");
    if (mem.checked) {
        check(mem.available_bytes > 0, "available_bytes should be positive when checked=true");
        check(mem.source == "cgroup_v2" || mem.source == "cgroup_v1" || mem.source == "proc_meminfo",
              "source should be one of the three documented values, got: " + mem.source);
    }

    // --- estimated_bookkeeping_bytes: pure, deterministic, no I/O ---
    static_assert(estimated_bookkeeping_bytes(0) == 256);
    static_assert(estimated_bookkeeping_bytes(1000) == 1000 * 8 + 256);
    check(estimated_bookkeeping_bytes(1000) == 8256, "estimated_bookkeeping_bytes(1000) == 8256");

    // --- verify_safe_to_allocate: a small, obviously-fine request must NOT throw ---
    try {
        verify_safe_to_allocate(100);
        check(true, "verify_safe_to_allocate(100) does not throw");
    } catch (...) {
        check(false, "verify_safe_to_allocate(100) should not throw");
    }

    // --- verify_safe_to_allocate: the exact Session 3 danger-zone
    // value (1 billion, empirically confirmed OOM-killed in that
    // session without this check) must throw a clean, catchable
    // HexcoreOOMException -- but only if this platform's available
    // memory is actually below what 1B blocks' bookkeeping would need
    // (skip the assertion, don't fail, on a machine with enough RAM
    // that this legitimately fits -- the point is the LOGIC is
    // correct, not that every CI runner has exactly this sandbox's
    // ~3.8GB).
    if (mem.checked && estimated_bookkeeping_bytes(1'000'000'000) > mem.available_bytes) {
        try {
            verify_safe_to_allocate(1'000'000'000);
            check(false, "verify_safe_to_allocate(1B) should throw on a memory-constrained machine");
        } catch (const HexcoreOOMException&) {
            check(true, "verify_safe_to_allocate(1B) throws HexcoreOOMException before the OOM-killer danger zone");
        }
    }

    // --- End-to-end: after catching the exception, the process must
    // be fully healthy -- prove it by doing real, normal work. ---
    {
        KVCacheConfig cfg;
        cfg.head_dim = 128;
        cfg.group_size = 32;
        cfg.num_layers = 2;
        cfg.num_kv_heads = 4;
        PagedKVCache cache(cfg, 100);
        cache.begin_sequence(0);
        bool ok = cache.grow_sequence(0, 50);
        check(ok, "process remains fully healthy for normal use after a caught HexcoreOOMException");
    }

    // --- Regression: confirm this addition changed NOTHING about
    // PagedKVCache's own constructor behavior -- it still throws a
    // clean std::bad_alloc for a truly absurd request (matches
    // ADVERSARIAL_TESTING_REPORT.md's original finding, re-verified
    // unchanged here since verify_safe_to_allocate is opt-in only).
    //
    // SKIPPED under AddressSanitizer: ASan's default
    // allocator_may_return_null=0 means IT aborts hard (SIGABRT, not
    // a catchable std::bad_alloc) on a single allocation this large --
    // that's ASan's own documented, intentional behavior (a hint to
    // developers that something worth investigating just happened),
    // not a HexCore defect, and not something this test can safely
    // work around from inside the same process (ASAN_OPTIONS is only
    // read at ASan's startup, before main() runs). The plain,
    // non-sanitized build (see this repo's CI, which builds and runs
    // every host test file BOTH with and without sanitizers) still
    // exercises this exact path.
#if !HEXCORE_TEST_ASAN_BUILD && !HEXCORE_TEST_TSAN_BUILD
    {
        // The constructor's std::bad_alloc for INT32_MAX blocks depends on the machine: with
        // Linux heuristic overcommit, a ~9 GB request is refused outright on a 4 GB box (clean
        // bad_alloc) but GRANTED on a 12+ GB box, after which zero-initialisation gets the
        // process OOM-killed (observed on a 12 GB Colab VM; this is the documented "danger
        // zone" that verify_safe_to_allocate() exists for). To make this regression check
        // deterministic everywhere, cap the address space (RLIMIT_AS) so the allocation MUST
        // fail with std::bad_alloc, then restore the limit.
        rlimit old_limit{};
        const bool have_limit = (::getrlimit(RLIMIT_AS, &old_limit) == 0);
        rlimit capped = old_limit;
        const rlim_t kCap = static_cast<rlim_t>(1) << 30;  // 1 GiB: far below the ~9 GB request, far above this test's own needs
        capped.rlim_cur = (old_limit.rlim_max != RLIM_INFINITY && old_limit.rlim_max < kCap) ? old_limit.rlim_max : kCap;
        if (have_limit && ::setrlimit(RLIMIT_AS, &capped) == 0) {
            KVCacheConfig cfg;
            cfg.head_dim = 128;
            cfg.group_size = 32;
            cfg.num_layers = 2;
            cfg.num_kv_heads = 4;
            bool threw_bad_alloc = false;
            try {
                PagedKVCache cache(cfg, INT32_MAX);
            } catch (const std::bad_alloc&) {
                threw_bad_alloc = true;
            }
            ::setrlimit(RLIMIT_AS, &old_limit);  // restore before any further work
            check(threw_bad_alloc, "num_phys_blocks=INT32_MAX must throw std::bad_alloc under a 1 GiB address-space cap (unchanged behavior)");
        } else {
            std::fprintf(stderr, "NOTE: could not set RLIMIT_AS; skipping the INT32_MAX/std::bad_alloc regression check "
                                 "(running it uncapped is unsafe on large-RAM machines: OOM-kill).\n");
        }
    }
#else
    std::fprintf(stderr,
        "NOTE: skipping the INT32_MAX/std::bad_alloc regression check under ASan "
        "(ASan's allocator_may_return_null=0 aborts hard instead of throwing -- "
        "see the comment above this #if; the same check is skipped under TSan, which needs "
        "its huge address-space reservation). Covered by the non-sanitized CI build instead.\n");
#endif

    if (g_failures == 0) {
        std::printf("OK: %d checks passed\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "FAILED: %d/%d checks failed\n", g_failures, g_checks);
    return 1;
}
