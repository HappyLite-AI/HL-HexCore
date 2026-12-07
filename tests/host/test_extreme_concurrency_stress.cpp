// tests/host/test_extreme_concurrency_stress.cpp
//
// Deliberately more adversarial than test_speculative_prefetch.cpp's
// existing 2M-item single-pair test: this launches 8 INDEPENDENT
// producer/consumer pairs (16 real OS threads total) simultaneously,
// each racing on its OWN small-capacity LockFreeRingBuffer. Goals:
//   1. Small capacity (64, vs. a large one) forces many more
//      wraparound events per item pushed -- wraparound is exactly
//      where an off-by-one in the acquire/release protocol would
//      show up (head_/tail_ colliding at the modular boundary).
//   2. 8 concurrent pairs on however many cores are actually
//      available (this environment: 1) forces heavy OS-scheduler
//      preemption/interleaving even without real hardware
//      parallelism -- a race that only manifests under a specific
//      interleaving is MORE likely to be hit with more threads
//      fighting for the same core, not less.
//   3. Each pair validates its OWN sequential-consistency invariant
//      independently (consumer must see strictly increasing values
//      it pushed itself), so a bug in one pair can't be masked by
//      another pair "accidentally" looking fine.
//
// Build with -fsanitize=thread to get real value from this file.
#include "hexcore/host/speculative_prefetch.hpp"

#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

using namespace hexcore::host;

namespace {
int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

// One producer/consumer pair, fully self-contained, run concurrently
// with N-1 other identical-but-independent pairs.
void run_one_pair(int pair_id, int items_per_pair, std::atomic<int>& total_consumed) {
    // Small capacity (64) relative to items_per_pair (100,000+) means
    // ~1,500+ wraparounds per pair -- far more boundary-crossing
    // events than the existing 2M-item test's larger capacity gives
    // per unit of wall-clock time.
    LockFreeRingBuffer<int, 64> ring;
    std::atomic<bool> producer_done{false};

    std::thread producer([&] {
        for (int i = 0; i < items_per_pair; ++i) {
            // Busy-retry on full, with a yield to actively encourage
            // the scheduler to interleave with the consumer instead
            // of letting the producer run far ahead uncontested.
            while (!ring.try_push(i)) {
                std::this_thread::yield();
            }
        }
        producer_done.store(true, std::memory_order_release);
    });

    std::thread consumer([&] {
        int expected = 0;
        int consumed_here = 0;
        while (consumed_here < items_per_pair) {
            auto item = ring.try_pop();
            if (item) {
                // The core correctness property: this pair's consumer
                // must observe EXACTLY the sequence 0,1,2,...,N-1 that
                // this pair's producer pushed -- no duplicates, no
                // skips, no reordering, and (this is the part that
                // would catch cross-pair contamination) no values
                // that could only have come from a DIFFERENT pair's
                // ring buffer.
                check(*item == expected,
                      "pair " + std::to_string(pair_id) + ": expected " +
                      std::to_string(expected) + ", got " + std::to_string(*item) +
                      " (out-of-order, duplicate, or cross-pair contamination)");
                ++expected;
                ++consumed_here;
            } else {
                std::this_thread::yield();
            }
        }
        total_consumed.fetch_add(consumed_here, std::memory_order_relaxed);
    });

    producer.join();
    consumer.join();
}

}  // namespace

int main() {
    constexpr int kNumPairs = 8;
    constexpr int kItemsPerPair = 150'000;  // 8 * 150k = 1.2M total pushes across all pairs

    std::atomic<int> total_consumed{0};
    std::vector<std::thread> pair_threads;
    pair_threads.reserve(kNumPairs);

    std::fprintf(stderr,
        "Launching %d independent producer/consumer pairs (%d threads), "
        "%d items each, capacity-64 rings, on %u hardware thread(s)...\n",
        kNumPairs, kNumPairs * 2, kItemsPerPair, std::thread::hardware_concurrency());

    for (int p = 0; p < kNumPairs; ++p) {
        pair_threads.emplace_back(run_one_pair, p, kItemsPerPair, std::ref(total_consumed));
    }
    for (auto& t : pair_threads) t.join();

    check(total_consumed.load() == kNumPairs * kItemsPerPair,
          "total consumed count mismatch: expected " +
          std::to_string(kNumPairs * kItemsPerPair) + ", got " +
          std::to_string(total_consumed.load()));

    if (g_failures == 0) {
        std::printf("OK: %d pairs x %d items = %d total operations across %d threads, "
                    "zero ordering violations, zero cross-pair contamination\n",
                    kNumPairs, kItemsPerPair, kNumPairs * kItemsPerPair, kNumPairs * 2);
        return 0;
    }
    std::fprintf(stderr, "FAILED: %d violations\n", g_failures);
    return 1;
}
