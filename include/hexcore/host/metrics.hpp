/// @file metrics.hpp
/// @brief Lightweight, header-only, allocation-free-after-construction
///        metrics collector for hexcore::host::PagedKVCache.
///
/// Tracks the three things flagged as missing observability in the
/// earlier project review:
///
///   1. Cache hit rate       -- record_cache_hit()/record_cache_miss(),
///                               read via hit_rate().
///   2. Active block count   -- a live gauge, set_active_block_count()
///                               (PagedKVCache keeps this in sync when
///                               a MetricsCollector is attached to it).
///   3. Allocation latency    -- record_allocation_latency(), or use the
///                               RAII ScopedTimer so you can't forget to
///                               stop the clock.
///
/// Design notes:
///   - All counters are std::atomic so a MetricsCollector can be shared
///     across threads (e.g. a scheduler thread driving PagedKVCache
///     while a separate metrics-export thread reads snapshots) without
///     external locking.
///   - Uses relaxed memory ordering throughout: these are independent
///     counters for monitoring/dashboards, not synchronization
///     primitives -- nothing else in the program depends on their
///     ordering relative to other memory operations.
///   - No dynamic allocation after construction, no exceptions thrown
///     by any method here -- safe to call from a hot path or from a
///     noexcept context.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>

namespace hexcore::host {

/// @brief Thread-safe, allocation-free-after-construction metrics
///        collector for PagedKVCache (cache hit rate, active block
///        count, allocation latency). See the @ref metrics.hpp
///        "file-level documentation" above for the full design
///        rationale.
class MetricsCollector {
public:
    MetricsCollector() = default;

    // Unit-conversion constant for the *_allocation_latency_us()
    // methods below, which store durations internally as
    // nanoseconds (see alloc_sum_ns_/alloc_min_ns_/alloc_max_ns_)
    // but report microseconds -- the more conventional unit for
    // allocator-latency dashboards/logs.
    static constexpr double kNanosPerMicro = 1000.0;

    // --- Cache hit rate ---------------------------------------------
    void record_cache_hit() noexcept { hits_.fetch_add(1, std::memory_order_relaxed); }
    void record_cache_miss() noexcept { misses_.fetch_add(1, std::memory_order_relaxed); }

    uint64_t cache_hits() const noexcept { return hits_.load(std::memory_order_relaxed); }
    uint64_t cache_misses() const noexcept { return misses_.load(std::memory_order_relaxed); }

    // Fraction in [0, 1]. Returns 0.0 (not NaN) when there have been no
    // accesses yet, so dashboards don't have to special-case startup.
    double hit_rate() const noexcept {
        const uint64_t h = cache_hits();
        const uint64_t m = cache_misses();
        const uint64_t total = h + m;
        return total == 0 ? 0.0 : static_cast<double>(h) / static_cast<double>(total);
    }

    // --- LRU eviction (only incremented when KVCacheConfig::enable_lru_eviction
    // is true -- see paged_kv_cache.hpp) -- a block that was reclaimed from
    // the evictable pool rather than reused via an explicit share_block()
    // revival or drawn from the never-touched free list. High eviction
    // pressure relative to allocation volume is the signal that
    // num_phys_blocks is undersized for the workload's actual reuse pattern.
    void record_block_eviction() noexcept { evictions_.fetch_add(1, std::memory_order_relaxed); }
    uint64_t block_eviction_count() const noexcept { return evictions_.load(std::memory_order_relaxed); }

    // --- Active block gauge ------------------------------------------
    // A gauge (can go up or down), unlike the monotonic counters above.
    void set_active_block_count(int64_t count) noexcept {
        active_blocks_.store(count, std::memory_order_relaxed);
    }
    void increment_active_blocks(int64_t delta = 1) noexcept {
        active_blocks_.fetch_add(delta, std::memory_order_relaxed);
    }
    int64_t active_block_count() const noexcept {
        return active_blocks_.load(std::memory_order_relaxed);
    }

    // --- Allocation latency --------------------------------------------
    // Deliberately NOT a full histogram (that needs bucket
    // configuration and more memory than a "lightweight" collector
    // should assume you want) -- running count/sum/min/max is enough
    // to compute a mean and catch pathological tail latency (max) with
    // O(1) memory and no locking.
    void record_allocation_latency(std::chrono::nanoseconds latency) noexcept {
        const int64_t ns = latency.count();
        alloc_count_.fetch_add(1, std::memory_order_relaxed);
        alloc_sum_ns_.fetch_add(ns, std::memory_order_relaxed);

        int64_t cur_min = alloc_min_ns_.load(std::memory_order_relaxed);
        while (ns < cur_min &&
               !alloc_min_ns_.compare_exchange_weak(cur_min, ns, std::memory_order_relaxed)) {
            // cur_min updated by compare_exchange_weak on failure; retry.
        }
        int64_t cur_max = alloc_max_ns_.load(std::memory_order_relaxed);
        while (ns > cur_max &&
               !alloc_max_ns_.compare_exchange_weak(cur_max, ns, std::memory_order_relaxed)) {
        }
    }

    uint64_t allocation_count() const noexcept { return alloc_count_.load(std::memory_order_relaxed); }

    double avg_allocation_latency_us() const noexcept {
        const uint64_t n = allocation_count();
        if (n == 0) return 0.0;
        const int64_t sum_ns = alloc_sum_ns_.load(std::memory_order_relaxed);
        return static_cast<double>(sum_ns) / static_cast<double>(n) / kNanosPerMicro;
    }

    double min_allocation_latency_us() const noexcept {
        if (allocation_count() == 0) return 0.0;
        return static_cast<double>(alloc_min_ns_.load(std::memory_order_relaxed)) / kNanosPerMicro;
    }

    double max_allocation_latency_us() const noexcept {
        if (allocation_count() == 0) return 0.0;
        return static_cast<double>(alloc_max_ns_.load(std::memory_order_relaxed)) / kNanosPerMicro;
    }

    // RAII helper: times its own scope and records the elapsed duration
    // as one allocation-latency sample on destruction. Use it so
    // "forgot to call record_allocation_latency on the early-return
    // path" can't happen:
    //
    //   {
    //       MetricsCollector::ScopedTimer timer(metrics);
    //       block = allocate_block();  // even if this throws, ~ScopedTimer still records
    //   }
    class ScopedTimer {
    public:
        explicit ScopedTimer(MetricsCollector& collector) noexcept
            : collector_(collector), start_(std::chrono::steady_clock::now()) {}

        ~ScopedTimer() {
            collector_.record_allocation_latency(std::chrono::steady_clock::now() - start_);
        }

        ScopedTimer(const ScopedTimer&) = delete;
        ScopedTimer& operator=(const ScopedTimer&) = delete;
        // Not movable either, and deliberately so (not merely
        // "implicitly deleted and left undeclared", which is what
        // clang-tidy's cppcoreguidelines-special-member-functions was
        // flagging): if a moved-from ScopedTimer's destructor ran
        // too, the same elapsed duration would be recorded TWICE --
        // once by the moved-from object, once by the moved-to one.
        // That's a real double-counting correctness bug a naive
        // `= default` move would introduce, not just a style gap.
        ScopedTimer(ScopedTimer&&) = delete;
        ScopedTimer& operator=(ScopedTimer&&) = delete;

    private:
        MetricsCollector& collector_;
        std::chrono::steady_clock::time_point start_;
    };

    // Resets every counter to its initial state. Not atomic as a whole
    // (each field resets independently) -- intended for test setup /
    // between-benchmark-run use, not for concurrent production reset.
    void reset() noexcept {
        hits_.store(0, std::memory_order_relaxed);
        misses_.store(0, std::memory_order_relaxed);
        evictions_.store(0, std::memory_order_relaxed);
        active_blocks_.store(0, std::memory_order_relaxed);
        alloc_count_.store(0, std::memory_order_relaxed);
        alloc_sum_ns_.store(0, std::memory_order_relaxed);
        alloc_min_ns_.store(std::numeric_limits<int64_t>::max(), std::memory_order_relaxed);
        alloc_max_ns_.store(0, std::memory_order_relaxed);
    }

    // Human-readable one-line snapshot, e.g. for a log line or a quick
    // debug print. For structured export (Prometheus, StatsD, etc.),
    // read the individual accessors above instead of parsing this.
    std::string to_string() const {
        std::ostringstream oss;
        oss << "hit_rate=" << hit_rate()
            << " (" << cache_hits() << " hits / " << cache_misses() << " misses)"
            << " evictions=" << block_eviction_count()
            << " active_blocks=" << active_block_count()
            << " alloc_latency_us[avg=" << avg_allocation_latency_us()
            << " min=" << min_allocation_latency_us()
            << " max=" << max_allocation_latency_us()
            << " n=" << allocation_count() << "]";
        return oss.str();
    }

private:
    std::atomic<uint64_t> hits_{0};
    std::atomic<uint64_t> misses_{0};
    std::atomic<uint64_t> evictions_{0};
    std::atomic<int64_t> active_blocks_{0};
    std::atomic<uint64_t> alloc_count_{0};
    std::atomic<int64_t> alloc_sum_ns_{0};
    std::atomic<int64_t> alloc_min_ns_{std::numeric_limits<int64_t>::max()};
    std::atomic<int64_t> alloc_max_ns_{0};
};

} // namespace hexcore::host
