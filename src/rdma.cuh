// ---------------------------------------------------------------------------------------------
// Direct RDMA exchange of the two GPUs' fp32 partials (QE_RDMA=1, two ranks, decode-sized messages).
//
// Same result as sum_peer's NCCL send/recv + k_add_f32: each rank computes own + peer in fp32, so
// both hold the same bits. Path of one exchange (sequence number seq, slot seq % RX_SLOTS):
//   GPU (k_rx): copies its partial into the pinned send slot and publishes seq in the mailbox,
//   proxy thread (CPU): sees the mailbox, posts an RDMA write of the slot to the peer's receive
//     slot, then an 8-byte inline RDMA write of the flag word to the peer's flag (same RC queue
//     pair: placed in order). The flag word describes the packet: seq << 24 | tag | format | n / 4,
//   GPU (k_rx, peer): waits for its flag to reach seq, compares the whole word with the one it
//     expects (same seq, format and length), and adds the received slot to its partial.
// The description is inside the flag word so that the receiver reads nothing more than before: a
// trailer on the data cost one more packet per exchange (payloads are whole multiples of the path
// MTU), and a separate description record read by every block after the wait cost 3 to 9 us per
// exchange (9.3 -> 12.4 us for 2048 floats, 18.7 -> 27.7 us for 16384), 2 to 3 % of decode speed.
// Pinned host memory is the GPU's own memory on GB10 (coherent), mapped into the GPU address space.
// Slot reuse is safe with RX_SLOTS >= 2: a rank reuses slot s only after the peer acknowledged
// (through its own later exchanges) every earlier exchange.
//
// Failures:
//   - set-up (rx_init): never fatal. Both ranks exchange a status over NCCL after each stage (local
//     resources, queue pair connection, self-test of the link); if either rank failed, BOTH fall back
//     to the NCCL exchange (g_rx stays false, which also turns whole-expert placement off).
//   - while serving: a kernel cannot leave its wait by itself and cannot call exit. The host watches
//     (rx_watch_tick, from the watchdog thread): an exchange the peer has not answered within
//     QE_RDMA_TIMEOUT_MS (default 5000, 0 = never), a packet whose flag word does not match (the kernel
//     reports it in the status words g_rx_st), or a failed completion. The host then releases the
//     waiting kernels (flags set to RX_RELEASE: they return without summing) and the process exits
//     with an error, so that a supervisor restarts both ranks.
// ---------------------------------------------------------------------------------------------
#pragma once
#include <infiniband/verbs.h>
#include <atomic>
#include <cerrno>
#include <cstdarg>
#include <thread>
#include <arpa/inet.h>

constexpr int RX_SLOTS = 4;
constexpr size_t RX_SLOT_FLOATS = 65536;  // 256 KB per slot (decode steps: T * 2 * H floats at most 64 K)
constexpr size_t RX_STRIDE = RX_SLOT_FLOATS;
// Flag word of an exchange: seq (40 bits) | tag 0xA (4) | format (4) | n / 4 (16). Monotonic in seq.
#define RX_WORD(seq, fmt, n) (((uint64_t)(seq) << 24) | (0xAull << 20) | ((uint64_t)(fmt) << 16) | (uint64_t)((n) / 4))
static_assert(RX_SLOT_FLOATS / 4 < 65536, "n / 4 must fit the flag word");
constexpr uint64_t RX_RELEASE = ~0ull;      // flag value written by the host to end a wait that cannot succeed
// Packet formats. The receiver never guesses the format from the length: both are in the flag word.
enum : int {
    RX_FMT_SUM = 0,   // n floats, summed
    RX_FMT_MOE8 = 1,  // whole-expert MoE packet: (n - 4) / 5 floats summed, the rest BF16 slots merged as bits
};

struct RxInfo { uint32_t qpn, psn, rkey_rb, rkey_fl; uint64_t rb, fl; uint8_t gid[16]; uint32_t ok, mtu; };

static bool g_rx = false;
static float *g_rx_sb = nullptr, *g_rx_rb = nullptr;           // host pointers
static float *g_rx_sb_d = nullptr, *g_rx_rb_d = nullptr;       // device pointers (same memory)
static volatile uint64_t *g_rx_mb = nullptr, *g_rx_fl = nullptr;      // mailbox (GPU -> proxy), flags (peer -> GPU)
static uint64_t *g_rx_mb_d = nullptr, *g_rx_fl_d = nullptr;
static volatile uint32_t* g_rx_st = nullptr; static uint32_t* g_rx_st_d = nullptr;  // status words (GPU -> host), see k_rx
static uint64_t g_rx_seq = 0; static unsigned* g_rx_done = nullptr; static int g_rx_blocks = 8;
static ibv_context* g_rx_ctx = nullptr; static ibv_pd* g_rx_pd = nullptr; static ibv_cq* g_rx_cq = nullptr; static ibv_qp* g_rx_qp = nullptr;
static ibv_mr *g_rx_mr_sb = nullptr, *g_rx_mr_rb = nullptr, *g_rx_mr_fl = nullptr;
static RxInfo g_rx_peer{};
struct RxItem { uint64_t seq; uint32_t n; int fmt; };
constexpr int RX_Q = 4096;
static RxItem g_rx_q[RX_Q]; static std::atomic<uint64_t> g_rx_tail{0}; static std::atomic<bool> g_rx_stop{false};
static std::thread g_rx_thread;
// Queue entries the proxy has consumed (published every 64): the host never overwrites an entry the
// proxy has not read yet (QE_GRAPH_RX=1 enqueues a whole step's exchanges at once).
static std::atomic<uint64_t> g_rx_consumed{0};
// One stream owns the RDMA queue. The base is a launch argument copied on
// that stream, never a host word overwritten while a graph is still running.
static __device__ uint64_t graph_rx_base;
__global__ void set_graph_rx_base(uint64_t seq) { graph_rx_base=seq; }
static void rx_reserve(uint64_t tail, size_t count) {
    if(count > RX_Q) abort();
    while(tail + count - g_rx_consumed.load(std::memory_order_acquire) > RX_Q)
        std::this_thread::yield();
}
// 0: not in use; 1: start-up self-test (a failure makes both ranks fall back to NCCL); 2: serving (a failure is fatal)
static std::atomic<int> g_rx_phase{0};
static std::atomic<bool> g_rx_bad{false}; static char g_rx_why[320] = "";
static int g_rx_timeout_ms = 5000;

// Ends every current and future wait of k_rx: the kernels return without summing.
static void rx_release() { if (g_rx_fl) for (int s = 0; s < RX_SLOTS; s++) g_rx_fl[s] = RX_RELEASE; }
// A failure of the exchange path seen by the host (any thread). While serving: message and exit (the
// state of this rank can no longer follow the peer's). During the self-test: recorded for rx_init.
static void rx_fail(const char* fmt, ...) {
    char b[320]; va_list ap; va_start(ap, fmt); vsnprintf(b, sizeof b, fmt, ap); va_end(ap);
    if (!g_rx_bad.exchange(true)) memcpy(g_rx_why, b, sizeof b);
    rx_release();
    if (g_rx_phase.load() == 2) {
        fprintf(stderr, "rank %d: FATAL: %s; exiting so that a supervisor restarts both ranks\n", g_rank, b);
        fflush(stderr); _exit(1);
    }
}

// Several blocks: each copies its share of the partial; the last block to finish publishes seq (its
// fence orders every block's copy before the mailbox write); each block then waits for the peer's
// flag and checks the word it read against the one it expects, then adds its own share. grid <= the GPU's SM
// count, so every block is resident while spinning. The wait has no clock: the host ends it
// (RX_RELEASE) when the peer does not answer in time. st: status words read by the host
// (st[0] != 0: mismatch, st[1..4] the peer's tag, length, format and seq, st[5..7] what this rank expected).
// GRAPH (QE_GRAPH_RX=1, whole step in one graph): seq is the exchange's ordinal in the graph, added to the
// base set on the stream by submit_rx; sb, rb, mb, fl are the arrays' starts and the kernel picks the slot.
template<bool GRAPH=false>
__global__ void __launch_bounds__(256) k_rx(float* __restrict__ buf, int n, int fmt, float* __restrict__ sb, volatile uint64_t* mb,
                                            const float* rb, volatile uint64_t* fl, uint64_t seq, unsigned* done, volatile uint32_t* st) {
    KT_SCOPE();
    if constexpr(GRAPH) {
        seq += graph_rx_base;
        const size_t slot=seq%RX_SLOTS;
        sb+=slot*RX_STRIDE; rb+=slot*RX_STRIDE;
        mb+=slot; fl+=slot;
    }
    float4* b4 = reinterpret_cast<float4*>(buf); float4* s4 = reinterpret_cast<float4*>(sb);
    const int n4 = n / 4, stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) s4[i] = b4[i];
    __shared__ bool last; __shared__ int bad;
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        last = atomicAdd(done, 1u) == gridDim.x - 1;
        if (last) { *done = 0; __threadfence_system(); *mb = seq; KT_RX(0); }
        const uint64_t want = RX_WORD(seq, fmt, n);
        uint64_t v = *fl;
        while ((v >> 24) < seq) v = *fl;
        if (blockIdx.x == 0) KT_RX(1);
        __threadfence_system();
        int b = 0;
        if (v == RX_RELEASE) b = 1;  // the host gave up on this exchange
        else if (v != want) {
            b = 2;
            if (blockIdx.x == 0) {
                st[1] = (unsigned)(v >> 20) & 15; st[2] = (unsigned)(v & 0xffff) * 4; st[3] = (unsigned)(v >> 16) & 15; st[4] = (unsigned)(v >> 24);
                st[5] = (unsigned)n; st[6] = (unsigned)fmt; st[7] = (unsigned)seq;
                __threadfence_system(); st[0] = 1;
            }
        }
        bad = b;
    }
    __syncthreads();
    if (bad) return;
    const volatile float4* r4 = reinterpret_cast<const volatile float4*>(rb);
    const int nsum4 = fmt == RX_FMT_MOE8 ? (n - 4) / 20 : n4;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 a = b4[i]; const float4 c = const_cast<const float4&>(r4[i]);
        // Whole-expert MoE packets: sum the shared projection; merge the disjoint BF16 slots (and the
        // 4 padding floats) as bits, never as floats.
        if (i >= nsum4) {
            uint4 u=reinterpret_cast<uint4*>(b4)[i];
            uint4 v=reinterpret_cast<const uint4*>(rb)[i];
            reinterpret_cast<uint4*>(b4)[i]=make_uint4(u.x|v.x,u.y|v.y,u.z|v.z,u.w|v.w);
            continue;
        }
        a.x += c.x; a.y += c.y; a.z += c.z; a.w += c.w;  // own + peer, as k_add_f32 (a[i] += b[i])
        b4[i] = a;
    }
}

static void rx_proxy() {
    uint64_t head = 0; long posted = 0;
    const uint64_t fault_seq = getenv("QE_RDMA_FAULT_SEQ") ? strtoull(getenv("QE_RDMA_FAULT_SEQ"), nullptr, 10) : 0;
    ibv_wc wc[32];
    while (!g_rx_stop.load(std::memory_order_relaxed)) {
        const int nc = ibv_poll_cq(g_rx_cq, 32, wc);  // completions only free the send queue
        for (int i = 0; i < nc; i++) if (wc[i].status != IBV_WC_SUCCESS) {
            rx_fail("RDMA completion error: %s (link down or peer rank gone)", ibv_wc_status_str(wc[i].status)); return;
        }
        if (nc < 0) { rx_fail("RDMA ibv_poll_cq failed"); return; }
        if (head == g_rx_tail.load(std::memory_order_acquire)) continue;
        const RxItem it = g_rx_q[head % RX_Q];
        const int slot = (int)(it.seq % RX_SLOTS);
        while (g_rx_mb[slot] != it.seq) { if (g_rx_stop.load(std::memory_order_relaxed)) return; }
        ibv_sge sd{(uint64_t)(g_rx_sb + slot * RX_STRIDE), it.n * 4u, g_rx_mr_sb->lkey};
        // QE_RDMA_FAULT_SEQ=<seq> (fault injection): that exchange is announced with another format
        uint64_t val = RX_WORD(it.seq, it.seq == fault_seq ? it.fmt + 1 : it.fmt, it.n);
        ibv_sge sf{(uint64_t)&val, 8u, 0};
        ibv_send_wr wf{}, wd{}, *bad = nullptr;
        wd.wr_id = 1; wd.sg_list = &sd; wd.num_sge = 1; wd.opcode = IBV_WR_RDMA_WRITE; wd.next = &wf;
        wd.wr.rdma.remote_addr = g_rx_peer.rb + (uint64_t)slot * RX_STRIDE * 4; wd.wr.rdma.rkey = g_rx_peer.rkey_rb;
        wf.wr_id = 2; wf.sg_list = &sf; wf.num_sge = 1; wf.opcode = IBV_WR_RDMA_WRITE;
        wf.send_flags = IBV_SEND_INLINE | ((++posted % 64) == 0 ? IBV_SEND_SIGNALED : 0);
        wf.wr.rdma.remote_addr = g_rx_peer.fl + (uint64_t)slot * 8; wf.wr.rdma.rkey = g_rx_peer.rkey_fl;
        int r = ibv_post_send(g_rx_qp, &wd, &bad);
        if (r) { rx_fail("RDMA ibv_post_send failed (%d)", r); return; }
        head++;
        if ((head&63)==0) g_rx_consumed.store(head,std::memory_order_release);
    }
}

// Called every few milliseconds by the watchdog thread while serving, and by the self-test.
static void rx_watch_tick() {
    if (!g_rx_phase.load()) return;
    if (g_rx_st[0] && !g_rx_bad.load())
        rx_fail("RDMA exchange %u: this rank expected %u floats in format %u, the peer sent %u floats in format %u as its exchange %u (tag %x): "
                "the ranks are out of step", g_rx_st[7], g_rx_st[5], g_rx_st[6], g_rx_st[2], g_rx_st[3], g_rx_st[4], g_rx_st[1]);
    if (g_rx_bad.load()) { rx_release(); return; }
    if (g_rx_timeout_ms <= 0) return;
    static uint64_t pend[RX_SLOTS]; static std::chrono::steady_clock::time_point since[RX_SLOTS];
    const auto now = std::chrono::steady_clock::now();
    for (int s = 0; s < RX_SLOTS; s++) {
        const uint64_t m = g_rx_mb[s], f = g_rx_fl[s] >> 24;  // published by this rank's GPU / answered by the peer
        if (f >= m) { pend[s] = 0; continue; }
        if (pend[s] != m) { pend[s] = m; since[s] = now; continue; }
        const long ms = (long)std::chrono::duration_cast<std::chrono::milliseconds>(now - since[s]).count();
        if (ms > g_rx_timeout_ms) { rx_fail("RDMA exchange %llu: no answer from the peer rank for %ld ms (QE_RDMA_TIMEOUT_MS=%d)", (unsigned long long)m, ms, g_rx_timeout_ms); return; }
    }
}

// One exchange: false when the message does not fit (the caller uses NCCL).
static bool rx_sum(float* buf, size_t n, cudaStream_t st, int fmt = RX_FMT_SUM) {
    if (!g_rx || n > RX_SLOT_FLOATS || (n & 3)) return false;
    const uint64_t seq = ++g_rx_seq; const int slot = (int)(seq % RX_SLOTS);
    const uint64_t t = g_rx_tail.load(std::memory_order_relaxed);
    rx_reserve(t,1);
    g_rx_q[t % RX_Q] = {seq, (uint32_t)n, fmt};
    g_rx_tail.store(t + 1, std::memory_order_release);
    const int nb = (int)std::min<size_t>((size_t)g_rx_blocks, (n / 4 + 255) / 256);
    k_rx<false><<<nb, 256, 0, st>>>(buf, (int)n, fmt, g_rx_sb_d + (size_t)slot * RX_STRIDE, g_rx_mb_d + slot,
                            g_rx_rb_d + (size_t)slot * RX_STRIDE, g_rx_fl_d + slot, seq, g_rx_done, g_rx_st_d);
    return true;
}

// Device of the exchange: QE_RDMA_DEV, else the first device of NCCL_IB_HCA (the link NCCL itself
// uses; "dev" or "dev:port", an exclusion list "^..." is ignored), else the DGX Spark's second port.
static std::string rx_device(int& port) {
    port = getenv("QE_RDMA_PORT") ? atoi(getenv("QE_RDMA_PORT")) : 1;
    if (const char* d = getenv("QE_RDMA_DEV")) if (*d) return d;
    if (const char* h = getenv("NCCL_IB_HCA")) {
        std::string s(h);
        if (!s.empty() && s[0] == '=') s.erase(0, 1);
        if (!s.empty() && s[0] != '^') {
            s = s.substr(0, s.find(','));
            const size_t c = s.find(':');
            if (c != std::string::npos) { if (!getenv("QE_RDMA_PORT") && atoi(s.c_str() + c + 1) > 0) port = atoi(s.c_str() + c + 1); s.erase(c); }
            if (!s.empty()) return s;
        }
    }
    return "rocep1s0f1";
}

// Local resources: device, protection domain, queue pair, pinned buffers, GID. false + reason on failure.
static bool rx_local(RxInfo& me, int& gidx, int& port, std::string& dev, char* why, size_t wn) {
    dev = rx_device(port);
    int nd = 0; ibv_device** dl = ibv_get_device_list(&nd);
    if (!dl) { snprintf(why, wn, "ibv_get_device_list failed (%s)", strerror(errno)); return false; }
    std::string have;
    for (int i = 0; i < nd; i++) {
        const char* nm = ibv_get_device_name(dl[i]);
        have += std::string(i ? " " : "") + nm;
        if (!g_rx_ctx && dev == nm) g_rx_ctx = ibv_open_device(dl[i]);
    }
    ibv_free_device_list(dl);
    if (!g_rx_ctx) { snprintf(why, wn, "device %s not found or not openable (devices here: %s; set QE_RDMA_DEV)", dev.c_str(), have.empty() ? "none" : have.c_str()); return false; }
    ibv_port_attr pa{};
    if (ibv_query_port(g_rx_ctx, port, &pa)) { snprintf(why, wn, "%s: cannot query port %d", dev.c_str(), port); return false; }
    if (pa.state != IBV_PORT_ACTIVE) { snprintf(why, wn, "%s port %d is not active (state %d)", dev.c_str(), port, (int)pa.state); return false; }
    me.mtu = (uint32_t)pa.active_mtu;
    g_rx_pd = ibv_alloc_pd(g_rx_ctx);
    if (!g_rx_pd) { snprintf(why, wn, "ibv_alloc_pd failed"); return false; }
    g_rx_cq = ibv_create_cq(g_rx_ctx, 1024, nullptr, nullptr, 0);
    if (!g_rx_cq) { snprintf(why, wn, "ibv_create_cq failed"); return false; }
    ibv_qp_init_attr qa{}; qa.send_cq = g_rx_cq; qa.recv_cq = g_rx_cq; qa.qp_type = IBV_QPT_RC; qa.sq_sig_all = 0;
    qa.cap.max_send_wr = 512; qa.cap.max_recv_wr = 1; qa.cap.max_send_sge = 1; qa.cap.max_recv_sge = 1; qa.cap.max_inline_data = 64;
    g_rx_qp = ibv_create_qp(g_rx_pd, &qa);
    if (!g_rx_qp) { snprintf(why, wn, "ibv_create_qp failed"); return false; }
    const size_t bytes = (size_t)RX_SLOTS * RX_STRIDE * 4;
    CK(cudaHostAlloc((void**)&g_rx_sb, bytes, cudaHostAllocMapped)); CK(cudaHostAlloc((void**)&g_rx_rb, bytes, cudaHostAllocMapped));
    uint64_t *mb, *fl; uint32_t* sw;
    CK(cudaHostAlloc((void**)&mb, 4096, cudaHostAllocMapped)); CK(cudaHostAlloc((void**)&fl, 4096, cudaHostAllocMapped));
    CK(cudaHostAlloc((void**)&sw, 4096, cudaHostAllocMapped));
    memset(mb, 0, 4096); memset(fl, 0, 4096); memset(sw, 0, 4096); g_rx_mb = mb; g_rx_fl = fl; g_rx_st = sw;
    CK(cudaHostGetDevicePointer((void**)&g_rx_sb_d, g_rx_sb, 0)); CK(cudaHostGetDevicePointer((void**)&g_rx_rb_d, g_rx_rb, 0));
    CK(cudaHostGetDevicePointer((void**)&g_rx_mb_d, mb, 0)); CK(cudaHostGetDevicePointer((void**)&g_rx_fl_d, fl, 0));
    CK(cudaHostGetDevicePointer((void**)&g_rx_st_d, sw, 0));
    g_rx_mr_sb = ibv_reg_mr(g_rx_pd, g_rx_sb, bytes, IBV_ACCESS_LOCAL_WRITE);
    g_rx_mr_rb = ibv_reg_mr(g_rx_pd, g_rx_rb, bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    g_rx_mr_fl = ibv_reg_mr(g_rx_pd, fl, 4096, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    if (!g_rx_mr_sb || !g_rx_mr_rb || !g_rx_mr_fl) { snprintf(why, wn, "ibv_reg_mr failed (%s; memlock limit?)", strerror(errno)); return false; }
    // RoCE v2 GID: the IPv4-mapped entry of the port (QE_RDMA_GID overrides the index)
    gidx = getenv("QE_RDMA_GID") ? atoi(getenv("QE_RDMA_GID")) : -1;
    ibv_gid gid{};
    if (gidx < 0) {
        for (int i = 0; i < 32; i++) {
            ibv_gid g{}; if (ibv_query_gid(g_rx_ctx, port, i, &g)) break;
            const uint8_t* r = g.raw;
            bool v4 = !r[0] && !r[1] && !r[2] && !r[3] && !r[4] && !r[5] && !r[6] && !r[7] && !r[8] && !r[9] && r[10] == 0xff && r[11] == 0xff;
            if (!v4) continue;
            char p[256], ty[32] = {0};
            snprintf(p, sizeof p, "/sys/class/infiniband/%s/ports/%d/gid_attrs/types/%d", dev.c_str(), port, i);
            FILE* f = fopen(p, "r"); if (!f) continue;
            if (!fgets(ty, sizeof ty, f)) ty[0] = 0;
            fclose(f);
            if (strstr(ty, "v2")) { gidx = i; break; }
        }
    }
    if (gidx < 0 || ibv_query_gid(g_rx_ctx, port, gidx, &gid)) { snprintf(why, wn, "%s port %d has no RoCE v2 IPv4 GID (no address on the link? QE_RDMA_GID overrides)", dev.c_str(), port); return false; }
    me.qpn = g_rx_qp->qp_num; me.psn = 0x1234 + g_rank; me.rkey_rb = g_rx_mr_rb->rkey; me.rkey_fl = g_rx_mr_fl->rkey;
    me.rb = (uint64_t)g_rx_rb; me.fl = (uint64_t)fl; memcpy(me.gid, gid.raw, 16);
    return true;
}

// Queue pair to the peer (path MTU: the smaller of the two ports' active MTU).
static bool rx_connect(const RxInfo& me, int gidx, int port, char* why, size_t wn) {
    ibv_qp_attr a{};
    a.qp_state = IBV_QPS_INIT; a.pkey_index = 0; a.port_num = port; a.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_LOCAL_WRITE;
    if (ibv_modify_qp(g_rx_qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS)) { snprintf(why, wn, "queue pair INIT failed (%s)", strerror(errno)); return false; }
    a = {}; a.qp_state = IBV_QPS_RTR; a.path_mtu = (ibv_mtu)std::min<uint32_t>({me.mtu, g_rx_peer.mtu, (uint32_t)IBV_MTU_4096});
    a.dest_qp_num = g_rx_peer.qpn; a.rq_psn = g_rx_peer.psn;
    a.max_dest_rd_atomic = 1; a.min_rnr_timer = 12;
    a.ah_attr.is_global = 1; memcpy(a.ah_attr.grh.dgid.raw, g_rx_peer.gid, 16); a.ah_attr.grh.sgid_index = gidx; a.ah_attr.grh.hop_limit = 1;
    a.ah_attr.port_num = port;
    if (ibv_modify_qp(g_rx_qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER)) {
        snprintf(why, wn, "queue pair RTR failed (%s)", strerror(errno)); return false;
    }
    a = {}; a.qp_state = IBV_QPS_RTS; a.timeout = 14; a.retry_cnt = 7; a.rnr_retry = 7; a.sq_psn = me.psn; a.max_rd_atomic = 1;
    if (ibv_modify_qp(g_rx_qp, &a, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC)) {
        snprintf(why, wn, "queue pair RTS failed (%s)", strerror(errno)); return false;
    }
    return true;
}

// Known patterns exchanged both ways before serving: every slot once, both packet formats. A link
// that does not carry the writes ends in the time-out, a wrong sum in a mismatch: both make rx_init
// fall back. QE_RDMA_SELFTEST_FAIL=<rank> makes that rank report a failure (fault injection).
static bool rx_selftest(char* why, size_t wn) {
    struct Case { size_t n; int fmt; } cases[] = {{2048, RX_FMT_SUM}, {RX_SLOT_FLOATS, RX_FMT_SUM}, {(size_t)5 * 5 * H + 4, RX_FMT_MOE8}, {4096, RX_FMT_SUM}};
    float* buf; CK(cudaMalloc(&buf, RX_SLOT_FLOATS * 4));
    cudaStream_t ts; CK(cudaStreamCreate(&ts));
    std::vector<uint32_t> h(RX_SLOT_FLOATS), r(RX_SLOT_FLOATS);
    auto pat = [](int rank, int it, size_t i) { return (float)((i * 7 + it * 13 + rank * 1000003) % 9973) * 0.37f; };
    auto bits = [](int rank, int it, size_t i) { return (uint32_t)((i * 2654435761u + it * 40503u) ^ (rank ? 0x5a5a0000u : 0x0000a5a5u)); };
    bool ok = true; int it = 0;
    for (const Case& c : cases) {
        const size_t nsum = c.fmt == RX_FMT_MOE8 ? (c.n - 4) / 5 : c.n;
        for (size_t i = 0; i < c.n; i++) {
            if (i < nsum) { float f = pat(g_rank, it, i); memcpy(&h[i], &f, 4); }
            else h[i] = bits(g_rank, it, i);
        }
        CK(cudaMemcpy(buf, h.data(), c.n * 4, cudaMemcpyHostToDevice));
        rx_sum(buf, c.n, ts, c.fmt);
        for (;;) {  // the kernel waits for the peer: the host bounds the wait
            const cudaError_t q = cudaStreamQuery(ts);
            if (q == cudaSuccess) break;
            if (q != cudaErrorNotReady) CK(q);
            rx_watch_tick();
            usleep(200);
        }
        CK(cudaMemcpy(r.data(), buf, c.n * 4, cudaMemcpyDeviceToHost));
        rx_watch_tick();
        if (g_rx_bad.load()) { snprintf(why, wn, "self-test exchange %d (%zu floats, format %d): %s", it + 1, c.n, c.fmt, g_rx_why); ok = false; break; }
        size_t wrong = 0;
        for (size_t i = 0; i < c.n; i++) {
            uint32_t ex;
            if (i < nsum) { volatile float a = pat(g_rank, it, i), o = pat(1 - g_rank, it, i); volatile float s = a + o; float sv = s; memcpy(&ex, &sv, 4); }  // volatile: no host fma contraction
            else ex = bits(0, it, i) | bits(1, it, i);
            if (r[i] != ex) wrong++;
        }
        if (wrong) { snprintf(why, wn, "self-test exchange %d (%zu floats, format %d): %zu wrong values", it + 1, c.n, c.fmt, wrong); ok = false; break; }
        it++;
    }
    CK(cudaStreamDestroy(ts)); CK(cudaFree(buf));
    if (ok && getenv("QE_RDMA_SELFTEST_FAIL") && atoi(getenv("QE_RDMA_SELFTEST_FAIL")) == g_rank) { snprintf(why, wn, "self-test failure injected (QE_RDMA_SELFTEST_FAIL)"); ok = false; }
    return ok;
}

static void rx_teardown() {
    g_rx_phase = 0; g_rx = false;
    g_rx_stop = true; if (g_rx_thread.joinable()) g_rx_thread.join();
    cudaDeviceSynchronize();  // a released kernel may still be finishing
    if (g_rx_qp) ibv_destroy_qp(g_rx_qp);
    for (ibv_mr* m : {g_rx_mr_sb, g_rx_mr_rb, g_rx_mr_fl}) if (m) ibv_dereg_mr(m);
    if (g_rx_cq) ibv_destroy_cq(g_rx_cq);
    if (g_rx_pd) ibv_dealloc_pd(g_rx_pd);
    if (g_rx_ctx) ibv_close_device(g_rx_ctx);
    for (void* p : {(void*)g_rx_sb, (void*)g_rx_rb, (void*)g_rx_mb, (void*)g_rx_fl, (void*)g_rx_st}) if (p) cudaFreeHost(p);
    if (g_rx_done) cudaFree(g_rx_done);
    g_rx_qp = nullptr; g_rx_mr_sb = g_rx_mr_rb = g_rx_mr_fl = nullptr; g_rx_cq = nullptr; g_rx_pd = nullptr; g_rx_ctx = nullptr;
    g_rx_sb = g_rx_rb = nullptr; g_rx_mb = g_rx_fl = nullptr; g_rx_st = nullptr; g_rx_done = nullptr;
    g_rx_bad = false; g_rx_seq = 0; g_rx_tail = 0; g_rx_consumed = 0;
}

// Both ranks' status of a set-up stage, over NCCL: true when both succeeded. Either rank's failure makes
// both fall back, so the two ranks always use the same exchange path.
static bool rx_agree(bool ok, const char* stage, const char* why) {
    int* d; CK(cudaMalloc(&d, 2 * sizeof(int)));
    int v = ok ? 1 : 0, all[2];
    CK(cudaMemcpy(d + g_rank, &v, sizeof(int), cudaMemcpyHostToDevice));
    NC(ncclAllGather(d + g_rank, d, 1, ncclInt, g_comm, 0));
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(all, d, sizeof(all), cudaMemcpyDeviceToHost)); CK(cudaFree(d));
    if (all[0] && all[1]) return true;
    if (!ok) fprintf(stderr, "rank %d: RDMA exchange not available (%s: %s)\n", g_rank, stage, why);
    else fprintf(stderr, "rank %d: RDMA exchange not available: rank %d failed its %s (see its log)\n", g_rank, 1 - g_rank, stage);
    fprintf(stderr, "rank %d: both ranks fall back to the NCCL exchange; whole-expert placement (QE_MOE_WHOLE) is off\n", g_rank);
    rx_teardown();
    return false;
}

// Sets up the exchange with the peer (details and stage results exchanged through NCCL) and starts the
// proxy thread. Both ranks must call it (the handshake checks that QE_RDMA is the same on both).
// Returns true when the RDMA exchange is in use on BOTH ranks, false when both fell back to NCCL.
static bool rx_init() {
    char why[512] = ""; int gidx = -1, port = 1; std::string dev;
    if (getenv("QE_RDMA_TIMEOUT_MS")) g_rx_timeout_ms = atoi(getenv("QE_RDMA_TIMEOUT_MS"));
    RxInfo me{};
    me.ok = rx_local(me, gidx, port, dev, why, sizeof why) ? 1 : 0;
    // exchange through NCCL (both ranks already share a communicator); a rank that failed still takes part
    RxInfo* d; CK(cudaMalloc(&d, 2 * sizeof(RxInfo)));
    CK(cudaMemcpy(d + g_rank, &me, sizeof(me), cudaMemcpyHostToDevice));
    NC(ncclAllGather(d + g_rank, d, sizeof(RxInfo), ncclUint8, g_comm, 0));
    CK(cudaDeviceSynchronize());
    RxInfo all[2]; CK(cudaMemcpy(all, d, sizeof(all), cudaMemcpyDeviceToHost)); CK(cudaFree(d));
    g_rx_peer = all[1 - g_rank];
    if (!all[0].ok || !all[1].ok) {
        if (!me.ok) fprintf(stderr, "rank %d: RDMA exchange not available (%s)\n", g_rank, why);
        else fprintf(stderr, "rank %d: RDMA exchange not available: rank %d could not set it up (see its log)\n", g_rank, 1 - g_rank);
        fprintf(stderr, "rank %d: both ranks fall back to the NCCL exchange; whole-expert placement (QE_MOE_WHOLE) is off\n", g_rank);
        rx_teardown();
        return false;
    }
    // both queue pairs must be ready before the first write: the status round trip also orders that
    if (!rx_agree(rx_connect(me, gidx, port, why, sizeof why), "queue pair connection", why)) return false;
    CK(cudaMalloc(&g_rx_done, 4)); CK(cudaMemset(g_rx_done, 0, 4));
    if (getenv("QE_RDMA_BLOCKS")) g_rx_blocks = std::max(1, atoi(getenv("QE_RDMA_BLOCKS")));
    g_rx_stop = false; g_rx_bad = false; g_rx_phase = 1;
    g_rx_thread = std::thread(rx_proxy);
    if (const char* c = getenv("QE_RDMA_CPU")) {
        cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(atoi(c), &cs); pthread_setaffinity_np(g_rx_thread.native_handle(), sizeof(cs), &cs);
    }
    g_rx = true;  // rx_sum is usable for the self-test
    const bool st_ok = rx_selftest(why, sizeof why);
    if (!rx_agree(st_ok, "link self-test", why)) return false;
    g_rx_thread.detach();
    g_rx_phase = 2;
    fprintf(stderr, "rank %d: RDMA exchange ready (%s port %d, gid %d, path MTU %d, self-test passed, time-out %d ms)\n", g_rank, dev.c_str(), port, gidx,
            128 << std::min<uint32_t>({me.mtu, g_rx_peer.mtu, (uint32_t)IBV_MTU_4096}), g_rx_timeout_ms);
    return true;
}

// QE_GRAPH_RX=1: a step's exchanges captured in its single graph. During capture only the length and
// format of each exchange are recorded (packed in one word: format << 20 | n, n <= RX_SLOT_FLOATS < 2^20)
// with its ordinal in the graph. On replay submit_rx reserves all queue entries before publication.
// Eager exchanges share the same sequence.
static uint32_t rx_pkt(size_t n, int fmt) { return (uint32_t)fmt << 20 | (uint32_t)n; }
static void capture_rx(float* buf,size_t n,cudaStream_t st,std::vector<uint32_t>& pkts,int fmt=RX_FMT_SUM) {
    if (!n || n>RX_SLOT_FLOATS || (n&3)) abort();
    pkts.push_back(rx_pkt(n,fmt));
    int nb=std::min(g_rx_blocks,int((n/4+255)/256));
    KTP("rx"); KTL();
    k_rx<true><<<nb,256,0,st>>>(buf,int(n),fmt,g_rx_sb_d,g_rx_mb_d,g_rx_rb_d,g_rx_fl_d,pkts.size(),g_rx_done,g_rx_st_d);
}
static void submit_rx(const std::vector<uint32_t>& pkts,cudaStream_t st) {
    const uint64_t tail=g_rx_tail.load(std::memory_order_relaxed);
    rx_reserve(tail,pkts.size());
    set_graph_rx_base<<<1,1,0,st>>>(g_rx_seq);
    for(size_t i=0;i<pkts.size();++i)
        g_rx_q[(tail+i)%RX_Q]={++g_rx_seq,pkts[i]&0xfffffu,(int)(pkts[i]>>20)};
    g_rx_tail.store(tail+pkts.size(),std::memory_order_release);
}
