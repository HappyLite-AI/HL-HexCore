// tests/host/test_prometheus_hardening.cpp
//
// Regression tests for the exporter hardening:
//   1. default bind is loopback (not every interface)
//   2. an idle / silent client cannot block scrapes (slowloris)
//   3. abruptly-reset clients cannot kill the process (SIGPIPE) or the loop
//   4. invalid bind_address is rejected synchronously
#include "hexcore/host/prometheus_exporter.hpp"

#include <chrono>
#include <cstdio>
#include <string>
#include <thread>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

using namespace hexcore::host;

static int g_checks = 0, g_failures = 0;
#define CHECK(c) do { ++g_checks; if (!(c)) { ++g_failures; std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

static int connect_to(uint16_t port) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0) { ::close(fd); return -1; }
    return fd;
}

// Returns true if a full "200 OK" response arrives within timeout_s.
static bool scrape_ok(uint16_t port, int timeout_s) {
    int fd = connect_to(port);
    if (fd < 0) return false;
    timeval tv{timeout_s, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    const std::string req = "GET /metrics HTTP/1.1\r\nHost: x\r\n\r\n";
    ::send(fd, req.data(), req.size(), MSG_NOSIGNAL);
    char buf[4096];
    std::string resp;
    ssize_t n;
    while ((n = ::recv(fd, buf, sizeof(buf), 0)) > 0) resp.append(buf, static_cast<size_t>(n));
    ::close(fd);
    return resp.find("200 OK") != std::string::npos;
}

int main() {
    MetricsCollector m;
    constexpr uint16_t kPort = 19731;
    {
        PrometheusExporter e(m, kPort);
        e.start();
        CHECK(scrape_ok(kPort, 5));

        // 1. loopback only: connecting via a non-loopback local address must fail.
        //    (127.0.0.2 is loopback-range but not the bound 127.0.0.1 address.)
        {
            int fd = ::socket(AF_INET, SOCK_STREAM, 0);
            sockaddr_in a{};
            a.sin_family = AF_INET;
            a.sin_port = htons(kPort);
            ::inet_pton(AF_INET, "127.0.0.2", &a.sin_addr);
            CHECK(::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0);
            ::close(fd);
        }

        // 2. an idle client must not block a real scrape for longer than the I/O timeout
        int idle = connect_to(kPort);
        CHECK(idle >= 0);
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(scrape_ok(kPort, 6));
        const auto dt = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - t0).count();
        CHECK(dt <= 4);
        ::close(idle);

        // 3. 200 clients that connect, send, and reset immediately
        for (int i = 0; i < 200; ++i) {
            int fd = connect_to(kPort);
            if (fd < 0) continue;
            const char* req = "GET /metrics HTTP/1.1\r\n\r\n";
            ::send(fd, req, std::strlen(req), MSG_NOSIGNAL);
            linger lg{1, 0};
            ::setsockopt(fd, SOL_SOCKET, SO_LINGER, &lg, sizeof(lg));
            ::close(fd);
        }
        CHECK(scrape_ok(kPort, 5));  // process alive, loop alive
        e.stop();
    }

    // 4. bad bind address
    {
        PrometheusExporter bad(m, kPort + 1, "hexcore_", "not-an-ip");
        bool threw = false;
        try { bad.start(); } catch (const std::runtime_error&) { threw = true; }
        CHECK(threw);
    }

    if (g_failures == 0) { std::printf("OK: %d checks passed\n", g_checks); return 0; }
    std::printf("FAILED: %d of %d\n", g_failures, g_checks);
    return 1;
}
