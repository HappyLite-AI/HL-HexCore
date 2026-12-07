/// @file prometheus_exporter.hpp
/// @brief Exposes a hexcore::host::MetricsCollector over HTTP in
///        Prometheus text exposition format.
///
/// See https://prometheus.io/docs/instrumenting/exposition_formats/ --
/// a standard Prometheus server (or `curl` + any OpenTelemetry
/// Collector with a prometheus receiver) can scrape it without any
/// hexcore-specific client.
///
/// Design notes:
///   - Header-only, POSIX sockets only (no external HTTP/metrics
///     library dependency) -- consistent with the rest of hexcore::host
///     staying dependency-free.
///   - Runs its own accept loop on a background std::thread. One
///     connection handled at a time (a metrics-scrape endpoint is hit
///     rarely, by one scraper, every 15-60s -- this is not a
///     general-purpose web server and doesn't try to be).
///   - Every request gets a fresh snapshot from MetricsCollector's
///     already-thread-safe atomic accessors; no locking needed here.
///   - Linux/macOS only (POSIX sockets). Not tested on Windows.
///
/// @par Usage
/// @code
///   hexcore::host::MetricsCollector metrics;
///   hexcore::host::PrometheusExporter exporter(metrics, /*port=*/9464);
///   exporter.start();
///   // ... run your service; GET http://localhost:9464/metrics ...
///   exporter.stop();  // also called by destructor if still running
/// @endcode
#pragma once

#include "hexcore/host/metrics.hpp"

#include <atomic>
#include <array>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

#include <arpa/inet.h>
#include <poll.h>
#include <sys/time.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

namespace hexcore::host {

/// @brief Serves a MetricsCollector snapshot over HTTP in Prometheus
///        text exposition format. See the @ref prometheus_exporter.hpp
///        "file-level documentation" above for usage and design notes.
class PrometheusExporter {
public:
    // metrics must outlive this exporter. namespace_prefix is
    // prepended to every metric name (default "hexcore_").
    //
    // bind_address: dotted-quad IPv4 address to listen on. SECURITY: the
    // default is loopback ("127.0.0.1") so the endpoint is NOT exposed
    // on every network interface unless the caller opts in explicitly
    // (pass "0.0.0.0" to restore the old listen-everywhere behavior).
    // The endpoint has no authentication; put it behind a firewall or
    // a reverse proxy if you expose it.
    explicit PrometheusExporter(const MetricsCollector& metrics, uint16_t port,
                                 std::string namespace_prefix = "hexcore_",
                                 std::string bind_address = "127.0.0.1")
        : metrics_(metrics), port_(port), prefix_(std::move(namespace_prefix)),
          bind_address_(std::move(bind_address)) {}

    ~PrometheusExporter() { stop(); }

    PrometheusExporter(const PrometheusExporter&) = delete;
    PrometheusExporter& operator=(const PrometheusExporter&) = delete;
    // Not movable either: render() takes a `const MetricsCollector&`
    // by reference, and the accept thread captures `this` -- moving
    // this object out from under a running accept thread would leave
    // it operating on a stale address. Deleted explicitly (Rule of
    // Five) rather than left to the implicit deletion clang-tidy
    // flagged, so the "no move" is a documented decision, not an
    // oversight.
    PrometheusExporter(PrometheusExporter&&) = delete;
    PrometheusExporter& operator=(PrometheusExporter&&) = delete;

    // Binds the listening socket and starts the accept loop on a
    // background thread. Throws std::runtime_error if the socket
    // can't be created/bound/listened on (e.g. port already in use) --
    // this happens synchronously, before start() returns, so a caller
    // knows immediately whether the exporter is actually up.
    void start() {
        if (running_.load(std::memory_order_acquire)) {
            throw std::runtime_error("PrometheusExporter::start() called while already running");
        }

        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd_ < 0) {
            throw std::runtime_error(std::string("socket() failed: ") + std::strerror(errno));
        }

        int opt = 1;
        ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        if (::inet_pton(AF_INET, bind_address_.c_str(), &addr.sin_addr) != 1) {
            ::close(listen_fd_);
            listen_fd_ = -1;
            throw std::runtime_error("invalid bind_address (expected dotted-quad IPv4): " + bind_address_);
        }
        addr.sin_port = htons(port_);

        if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            const std::string err = std::strerror(errno);
            ::close(listen_fd_);
            listen_fd_ = -1;
            throw std::runtime_error("bind() failed on port " + std::to_string(port_) + ": " + err);
        }

        // Backlog of 16 pending connections: generous for a
        // metrics-scrape endpoint hit by one Prometheus server every
        // 15-60s (see this file's header comment) -- not tuned for
        // general-purpose web-server load.
        constexpr int kListenBacklog = 16;
        if (::listen(listen_fd_, kListenBacklog) < 0) {
            const std::string err = std::strerror(errno);
            ::close(listen_fd_);
            listen_fd_ = -1;
            throw std::runtime_error(std::string("listen() failed: ") + err);
        }

        running_.store(true, std::memory_order_release);
        accept_thread_ = std::thread(&PrometheusExporter::accept_loop, this);
    }

    // Idempotent: safe to call even if start() was never called or
    // stop() was already called.
    void stop() {
        if (!running_.exchange(false, std::memory_order_acq_rel)) {
            return;
        }
        // Order matters (data-race fix, found with ThreadSanitizer): the
        // accept thread reads listen_fd_, so it must be stopped and joined
        // BEFORE listen_fd_ is written or the descriptor is closed.
        // shutdown() alone is enough to unblock accept() on Linux.
        if (listen_fd_ >= 0) {
            ::shutdown(listen_fd_, SHUT_RDWR);
        }
        if (accept_thread_.joinable()) {
            accept_thread_.join();
        }
        if (listen_fd_ >= 0) {
            ::close(listen_fd_);
            listen_fd_ = -1;
        }
    }

    bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }
    uint16_t port() const noexcept { return port_; }

    // Renders the current metrics snapshot as a standalone Prometheus
    // text-exposition-format string. Exposed as a public method (not
    // just used internally by the HTTP handler) so callers who want
    // to push to a Pushgateway, log it, or unit-test the format
    // directly can do so without spinning up a real socket.
    std::string render() const {
        std::ostringstream out;
        const std::string& p = prefix_;

        out << "# HELP " << p << "cache_hits_total Total cache hits.\n"
            << "# TYPE " << p << "cache_hits_total counter\n"
            << p << "cache_hits_total " << metrics_.cache_hits() << "\n";

        out << "# HELP " << p << "cache_misses_total Total cache misses.\n"
            << "# TYPE " << p << "cache_misses_total counter\n"
            << p << "cache_misses_total " << metrics_.cache_misses() << "\n";

        out << "# HELP " << p << "block_evictions_total Total blocks reclaimed via LRU "
               "eviction (only nonzero when KVCacheConfig::enable_lru_eviction is true).\n"
            << "# TYPE " << p << "block_evictions_total counter\n"
            << p << "block_evictions_total " << metrics_.block_eviction_count() << "\n";

        out << "# HELP " << p << "cache_hit_ratio Fraction of accesses that were hits, in [0,1].\n"
            << "# TYPE " << p << "cache_hit_ratio gauge\n"
            << p << "cache_hit_ratio " << metrics_.hit_rate() << "\n";

        out << "# HELP " << p << "active_blocks Currently active KV-cache blocks.\n"
            << "# TYPE " << p << "active_blocks gauge\n"
            << p << "active_blocks " << metrics_.active_block_count() << "\n";

        out << "# HELP " << p << "allocation_latency_microseconds_avg "
               "Mean block-allocation latency since last reset.\n"
            << "# TYPE " << p << "allocation_latency_microseconds_avg gauge\n"
            << p << "allocation_latency_microseconds_avg " << metrics_.avg_allocation_latency_us() << "\n";

        out << "# HELP " << p << "allocation_latency_microseconds_min "
               "Minimum observed block-allocation latency.\n"
            << "# TYPE " << p << "allocation_latency_microseconds_min gauge\n"
            << p << "allocation_latency_microseconds_min " << metrics_.min_allocation_latency_us() << "\n";

        out << "# HELP " << p << "allocation_latency_microseconds_max "
               "Maximum observed block-allocation latency.\n"
            << "# TYPE " << p << "allocation_latency_microseconds_max gauge\n"
            << p << "allocation_latency_microseconds_max " << metrics_.max_allocation_latency_us() << "\n";

        out << "# HELP " << p << "allocations_total Total number of timed allocation operations.\n"
            << "# TYPE " << p << "allocations_total counter\n"
            << p << "allocations_total " << metrics_.allocation_count() << "\n";

        return out.str();
    }

private:
    void accept_loop() {
        while (running_.load(std::memory_order_acquire)) {
            // Wake up periodically so stop() works on every platform
            // (shutdown()/close() from another thread is not guaranteed to
            // interrupt a blocking accept() on macOS/BSD).
            pollfd pfd{};
            pfd.fd = listen_fd_;
            pfd.events = POLLIN;
            if (::poll(&pfd, 1, kAcceptPollMillis) <= 0) continue;  // timeout/EINTR: re-check running_
            sockaddr_in client_addr{};
            socklen_t client_len = sizeof(client_addr);
            int client_fd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&client_addr), &client_len);
            if (client_fd < 0) {
                // Expected on shutdown: stop() calls shutdown() on listen_fd_,
                // which makes the blocked accept() return -1.
                if (!running_.load(std::memory_order_acquire)) break;
                continue;
            }
            handle_client(client_fd);
            ::close(client_fd);
        }
    }

    void handle_client(int client_fd) {
        // We don't need to parse the request beyond "did the client
        // send something and ask for a path" -- this endpoint always
        // serves the same content regardless of path, matching common
        // minimal-exporter behavior (Prometheus itself only ever
        // requests the configured metrics_path, so strict routing
        // adds complexity without real benefit here).
        // Buffer just needs to be large enough for a typical GET
        // request line + headers from a scraper (Prometheus's own
        // requests are well under 200 bytes); sized generously since
        // we discard the content anyway.
        constexpr size_t kRequestBufferSize = 2048;
        std::array<char, kRequestBufferSize> buf{};
        // Clients are served one at a time on the accept thread, so a
        // silent/slow peer must not be able to block it forever
        // (slowloris-style DoS): bound both the read and the write.
        timeval tv{};
        tv.tv_sec = kClientIoTimeoutSeconds;
        tv.tv_usec = 0;
        ::setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(client_fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        const ssize_t got = ::recv(client_fd, buf.data(), buf.size() - 1, 0);  // discard content; we don't route on it
        if (got <= 0) return;  // timeout, reset, or closed without sending a request

        const std::string body = render();
        std::ostringstream response;
        response << "HTTP/1.1 200 OK\r\n"
                  << "Content-Type: text/plain; version=0.0.4; charset=utf-8\r\n"
                  << "Content-Length: " << body.size() << "\r\n"
                  << "Connection: close\r\n"
                  << "\r\n"
                  << body;
        const std::string resp_str = response.str();
        // MSG_NOSIGNAL: a peer that disconnects mid-write must yield
        // EPIPE, not a process-killing SIGPIPE.
        ::send(client_fd, resp_str.data(), resp_str.size(), MSG_NOSIGNAL);
    }

    static constexpr int kClientIoTimeoutSeconds = 2;
    static constexpr int kAcceptPollMillis = 200;

    const MetricsCollector& metrics_;
    uint16_t port_;
    std::string prefix_;
    std::string bind_address_;
    int listen_fd_ = -1;
    std::atomic<bool> running_{false};
    std::thread accept_thread_;
};

}  // namespace hexcore::host
