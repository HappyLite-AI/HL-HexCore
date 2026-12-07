// tests/host/test_prometheus_exporter.cpp
//
// End-to-end test of PrometheusExporter: starts a real HTTP server on
// a real loopback socket, connects to it with a plain TCP client (no
// mocking), and validates both the HTTP framing and the Prometheus
// text-exposition-format body against known MetricsCollector state.
#include "hexcore/host/metrics.hpp"
#include "hexcore/host/prometheus_exporter.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <chrono>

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

// Minimal blocking HTTP GET over a raw socket -- no libcurl dependency.
std::string http_get(uint16_t port, const std::string& path) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) throw std::runtime_error("client socket() failed");

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);

    // Retry connect briefly -- the server thread may not have called
    // listen() yet the instant start() returns on a loaded CI box.
    int rc = -1;
    for (int attempt = 0; attempt < 50 && rc < 0; ++attempt) {
        rc = ::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
        if (rc < 0) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (rc < 0) {
        ::close(fd);
        throw std::runtime_error("client connect() failed after retries");
    }

    const std::string req = "GET " + path + " HTTP/1.1\r\nHost: localhost\r\n\r\n";
    ::send(fd, req.data(), req.size(), 0);

    std::string response;
    char buf[4096];
    ssize_t n;
    while ((n = ::recv(fd, buf, sizeof(buf), 0)) > 0) {
        response.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    return response;
}

}  // namespace

int main() {
    MetricsCollector metrics;

    // Seed known state so the response body is checkable exactly.
    metrics.record_cache_hit();
    metrics.record_cache_hit();
    metrics.record_cache_hit();
    metrics.record_cache_miss();
    metrics.set_active_block_count(42);
    metrics.record_allocation_latency(std::chrono::microseconds(100));
    metrics.record_allocation_latency(std::chrono::microseconds(300));

    const uint16_t port = 19464;  // high, unlikely-to-collide port for CI
    PrometheusExporter exporter(metrics, port);

    check(!exporter.is_running(), "exporter should not be running before start()");
    exporter.start();
    check(exporter.is_running(), "exporter should be running after start()");
    check(exporter.port() == port, "port() should return the configured port");

    // --- Real HTTP round trip over a real loopback socket ---
    const std::string response = http_get(port, "/metrics");

    check(response.find("HTTP/1.1 200 OK") == 0, "response should start with 200 OK status line");
    check(response.find("Content-Type: text/plain; version=0.0.4") != std::string::npos,
          "response should declare Prometheus exposition content-type");

    check(response.find("hexcore_cache_hits_total 3") != std::string::npos,
          "hits counter should read 3");
    check(response.find("hexcore_cache_misses_total 1") != std::string::npos,
          "misses counter should read 1");
    check(response.find("hexcore_active_blocks 42") != std::string::npos,
          "active_blocks gauge should read 42");
    check(response.find("# TYPE hexcore_cache_hits_total counter") != std::string::npos,
          "hits metric should be typed as counter (Prometheus format requirement)");
    check(response.find("# TYPE hexcore_active_blocks gauge") != std::string::npos,
          "active_blocks metric should be typed as gauge");
    check(response.find("# HELP hexcore_cache_hit_ratio") != std::string::npos,
          "every metric should have a HELP line");

    // hit_rate = 3/(3+1) = 0.75
    check(response.find("hexcore_cache_hit_ratio 0.75") != std::string::npos,
          "hit ratio should compute to 0.75");

    // --- Multiple sequential scrapes should each succeed independently ---
    for (int i = 0; i < 5; ++i) {
        const std::string r = http_get(port, "/metrics");
        check(r.find("200 OK") != std::string::npos, "repeated scrape #" + std::to_string(i) + " should succeed");
    }

    // --- Live update: a metric recorded after start() must show up on next scrape ---
    metrics.record_cache_hit();
    const std::string response2 = http_get(port, "/metrics");
    check(response2.find("hexcore_cache_hits_total 4") != std::string::npos,
          "scrape after a new record_cache_hit() should reflect the updated count (live, not snapshotted at start())");

    // --- Custom namespace prefix ---
    {
        PrometheusExporter exporter2(metrics, port + 1, "myapp_");
        exporter2.start();
        const std::string r = http_get(port + 1, "/metrics");
        check(r.find("myapp_cache_hits_total") != std::string::npos,
              "custom namespace prefix should be applied to metric names");
        exporter2.stop();
        check(!exporter2.is_running(), "exporter2 should report not running after stop()");
    }

    exporter.stop();
    check(!exporter.is_running(), "exporter should report not running after stop()");

    // stop() must be idempotent (destructor also calls it).
    exporter.stop();

    // start()/stop()/start() again on the same port must work (socket
    // actually released, not leaked).
    exporter.start();
    check(exporter.is_running(), "exporter should be able to restart after stop()");
    const std::string response3 = http_get(port, "/metrics");
    check(response3.find("200 OK") != std::string::npos, "restarted exporter should serve requests");
    exporter.stop();

    // --- Error paths found uncovered by coverage analysis: exercise them ---
    {
        // start() while already running must throw, not silently no-op
        // or leak a second listening socket.
        PrometheusExporter e(metrics, port + 2);
        e.start();
        bool threw = false;
        try {
            e.start();
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw, "calling start() twice should throw runtime_error, not silently succeed");
        e.stop();
    }
    {
        // bind() failure: two exporters can't listen on the same port
        // at once. The second start() must throw (and must not leave
        // its own listen_fd_ in a broken state -- verified by
        // checking is_running() reports false afterward).
        PrometheusExporter holder(metrics, port + 3);
        holder.start();
        PrometheusExporter conflicting(metrics, port + 3);
        bool threw = false;
        try {
            conflicting.start();
        } catch (const std::runtime_error& e) {
            threw = true;
            check(std::string(e.what()).find("bind() failed") != std::string::npos,
                  "bind failure message should mention bind() failed");
        }
        check(threw, "binding two exporters to the same port should throw on the second start()");
        check(!conflicting.is_running(), "exporter that failed to start should report not running");
        holder.stop();
    }

    if (g_failures == 0) {
        std::printf("OK: %d checks passed\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "FAILED: %d/%d checks failed\n", g_failures, g_checks);
    return 1;
}
