// tests/host/test_concurrent_misuse.cpp
//
// Deliberately misuses a SINGLE PagedKVCache instance from two real
// OS threads WITHOUT any external synchronization -- proving (not
// just documenting) the thread-safety contract stated on
// PagedKVCache's class-level doc comment. Build with
// -fsanitize=thread to get real value from this file; ThreadSanitizer
// MUST report a data race here, and that's the expected, correct
// result -- this is a demonstrative test in the same spirit as
// test_adversarial_contract_violation.cpp (which does the same thing
// for a deliberately-misused SPSC ring buffer), not a pass/fail
// correctness assertion.
//
// See ADVERSARIAL_TESTING_REPORT.md's "Session 4" for the exact
// TSan output this produces.
#include "hexcore/host/paged_kv_cache.hpp"

#include <atomic>
#include <cstdio>
#include <thread>

using namespace hexcore::host;

int main() {
    KVCacheConfig cfg;
    cfg.head_dim = 128;
    cfg.group_size = 32;
    cfg.num_layers = 2;
    cfg.num_kv_heads = 4;

    // Single shared instance, no mutex, no atomics wrapping it --
    // exactly the misuse the class doc comment now warns against.
    PagedKVCache cache(cfg, 64);

    std::printf("Ikkita thread bir xil PagedKVCache'ni tashqi sinxronizatsiyasiz "
                "chaqirmoqda (bu qasddan noto'g'ri ishlatish)...\n");

    // DETERMINISTIC demonstration (replaces an earlier free-running version that was flaky:
    // ThreadSanitizer only reported the race in ~25% of runs on a single-core machine, and under
    // AddressSanitizer the genuinely overlapping mutations corrupted the heap in ~20% of runs).
    //
    // The two threads take strict turns, so their accesses to the cache NEVER overlap in real
    // time (no heap corruption, safe in every build), but the hand-off uses only RELAXED atomics,
    // which establish no happens-before edge. ThreadSanitizer judges races by happens-before, not
    // by actual overlap, so it reports the unsynchronized cross-thread access every time, while
    // a plain build runs it harmlessly. (A real mutex or acquire/release hand-off here would be
    // the correct usage and would make TSan stay silent.)
    constexpr int kRounds = 20;
    std::atomic<int> turn{0};  // even: t1's turn, odd: t2's turn; RELAXED on purpose

    auto wait_for = [&](int value) {
        while (turn.load(std::memory_order_relaxed) != value) std::this_thread::yield();
    };

    std::thread t1([&] {
        for (int r = 0; r < kRounds; ++r) {
            wait_for(2 * r);
            const SeqId id = 10 * r;
            try {
                cache.begin_sequence(id);
                cache.grow_sequence(id, cfg.block_size);
                cache.end_sequence(id);
            } catch (...) {
                // Not asserting correctness, only that TSan observes the race.
            }
            turn.store(2 * r + 1, std::memory_order_relaxed);
        }
    });

    std::thread t2([&] {
        for (int r = 0; r < kRounds; ++r) {
            wait_for(2 * r + 1);
            const SeqId id = 10 * r + 1;
            try {
                cache.begin_sequence(id);
                cache.grow_sequence(id, cfg.block_size);
                cache.end_sequence(id);
            } catch (...) {
            }
            turn.store(2 * r + 2, std::memory_order_relaxed);
        }
    });

    t1.join();
    t2.join();

    std::printf("Ikkala thread ham tugadi. Agar ThreadSanitizer ostida ishga "
                "tushirilgan bo'lsa, yuqorida kamida bitta 'data race' "
                "hisoboti ko'rinishi kerak -- bu kutilgan, to'g'ri natija: "
                "PagedKVCache hujjatlashtirilganidek, tashqi sinxronizatsiyasiz "
                "ko'p-thread'da xavfsiz emas.\n");

    // Always exits 0 -- like test_adversarial_contract_violation.cpp,
    // this test's value is in what TSan reports, not in an assertion
    // here (a plain, non-TSan build has no way to detect the race at
    // all, so asserting pass/fail in that build would be meaningless).
    return 0;
}
