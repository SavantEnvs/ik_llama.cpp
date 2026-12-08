// Fuzz the ggml RPC server (ggml/src/ggml-rpc.cpp): ggml_backend_rpc_start_server ->
// rpc_serve_client -> rpc_server command dispatch (alloc/set/get/copy tensor, graph compute, ...).
// This is the repo's network-exposed protocol (examples/rpc/rpc-server).
//
// LLVMFuzzerInitialize starts the real server on a CPU backend at 127.0.0.1:<free port> in a
// detached thread, exactly as rpc-server does (no file cache). Per input, the harness opens a fresh
// connection, does the HELLO handshake the protocol requires, then sends the input verbatim as the
// client's command stream ([u8 cmd][u64 size][payload] frames, parsed by the server itself), closes
// its write side and drains the replies until the server closes the connection.
//
// State: rpc_serve_client builds a fresh rpc_server per connection and frees every buffer it
// allocated when the connection ends, and the server handles one connection at a time, so each
// input starts from a clean server. The CPU backend object is shared and read-only.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-rpc.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

static int g_port = 0;
static std::string g_endpoint;

enum { RPC_CMD_HELLO_ID = 14 };  // rpc_cmd::RPC_CMD_HELLO in ggml-rpc.cpp

static bool write_all(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    while (n > 0) {
        ssize_t w = send(fd, p, n, MSG_NOSIGNAL);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return false;
        p += w;
        n -= (size_t)w;
    }
    return true;
}

static int pick_free_port() {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = 0;
    socklen_t len = sizeof(a);
    int port = -1;
    if (bind(fd, (sockaddr *)&a, sizeof(a)) == 0 && getsockname(fd, (sockaddr *)&a, &len) == 0)
        port = ntohs(a.sin_port);
    close(fd);
    return port;
}

static int connect_server() {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = htons((uint16_t)g_port);
    if (connect(fd, (sockaddr *)&a, sizeof(a)) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

extern "C" int LLVMFuzzerInitialize(int *, char ***) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) { fprintf(stderr, "fuzz_rpc_server: no CPU backend\n"); abort(); }
    g_port = pick_free_port();
    if (g_port <= 0) { fprintf(stderr, "fuzz_rpc_server: no free loopback port\n"); abort(); }
    g_endpoint = "127.0.0.1:" + std::to_string(g_port);
    std::thread([cpu] {
        static ggml_backend_t devs[1];
        static size_t free_mem[1] = {(size_t)1 << 30}, total_mem[1] = {(size_t)1 << 30};
        devs[0] = cpu;
        ggml_backend_rpc_start_server(g_endpoint.c_str(), /*cache_dir=*/nullptr, 1, devs, free_mem, total_mem);
        fprintf(stderr, "fuzz_rpc_server: RPC server exited\n");
        abort();
    }).detach();
    // Wait for the listener (readiness, not a timeout on fuzzed code): a probe connection is a
    // client that disconnects before HELLO, which the server just drops.
    for (int i = 0; i < 5000; i++) {
        int fd = connect_server();
        if (fd >= 0) { close(fd); return 0; }
        usleep(1000);
    }
    fprintf(stderr, "fuzz_rpc_server: server did not start on %s\n", g_endpoint.c_str());
    abort();
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    int fd = connect_server();
    if (fd < 0) { fprintf(stderr, "fuzz_rpc_server: connect failed\n"); abort(); }
    // HELLO: [u8 cmd][u64 size=0]; the server answers with its 3-byte version.
    uint8_t hello[1 + 8] = {RPC_CMD_HELLO_ID};
    // Writer on its own thread so a large reply can't deadlock against our pending writes.
    std::thread writer([fd, data, size, &hello] {
        if (write_all(fd, hello, sizeof(hello)) && size > 0) write_all(fd, data, size);
        shutdown(fd, SHUT_WR);
    });
    uint8_t buf[65536];
    for (;;) {
        ssize_t r = recv(fd, buf, sizeof(buf), 0);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
    }
    writer.join();
    close(fd);
    return 0;
}
