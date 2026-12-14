#pragma once
#include <netinet/tcp.h>
#include <poll.h>
// ---------------------------------------------------------------------------------------------
// Watchdog thread (two ranks). A rank whose peer has gone must not wait for ever: it exits with an
// error so that its supervisor restarts it (and the peer's supervisor the peer). It watches
//   - the RDMA exchange (rx_watch_tick: no answer within QE_RDMA_TIMEOUT_MS, packet mismatch),
//   - the control connection: the peer's end closed (its process died, even killed) or, through TCP
//     keep-alive, its node unreachable for about 15 s. QE_PEER_GRACE_MS (default 2000) leaves an
//     orderly shutdown the time to finish first,
//   - NCCL's asynchronous error state.
// ---------------------------------------------------------------------------------------------
static void qe_die(const char* fmt, ...) {
    char b[320]; va_list ap; va_start(ap, fmt); vsnprintf(b, sizeof b, fmt, ap); va_end(ap);
    fprintf(stderr, "rank %d: FATAL: %s; exiting so that a supervisor restarts both ranks\n", g_rank, b);
    fflush(stderr);
    rx_release();
    _exit(1);
}
static void ctrl_keepalive(int fd) {
    int one = 1, idle = 5, intvl = 2, cnt = 5;
    setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof one);
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof idle);
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, sizeof intvl);
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sizeof cnt);
}
static void watchdog() {
    const int grace_ms = getenv("QE_PEER_GRACE_MS") ? atoi(getenv("QE_PEER_GRACE_MS")) : 2000;
    bool hup = false; std::chrono::steady_clock::time_point hup_t;
    for (;;) {
        usleep(20000);
        if (g_wd_stop.load()) return;
        rx_watch_tick();
        ncclResult_t r = ncclSuccess;
        if (ncclCommGetAsyncError(g_comm, &r) == ncclSuccess && r != ncclSuccess)
            qe_die("NCCL reports an asynchronous error (%s): link down or rank %d gone", ncclGetErrorString(r), 1 - g_rank);
        if (g_ctrl >= 0) {
            pollfd p{g_ctrl, POLLRDHUP, 0};
            if (poll(&p, 1, 0) > 0 && (p.revents & (POLLRDHUP | POLLHUP | POLLERR))) {
                const auto now = std::chrono::steady_clock::now();
                if (!hup) { hup = true; hup_t = now; }
                else if (std::chrono::duration_cast<std::chrono::milliseconds>(now - hup_t).count() > grace_ms && !g_wd_stop.load())
                    qe_die("rank %d closed the control connection (its process is gone or its node unreachable)", 1 - g_rank);
            }
        }
    }
}
static void watchdog_start() {
    if (g_world != 2) return;
    if (g_ctrl >= 0) ctrl_keepalive(g_ctrl);
    std::thread(watchdog).detach();
}
