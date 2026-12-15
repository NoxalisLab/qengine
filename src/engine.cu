// qengine: a dedicated inference engine for Qwen4-35B-A3B (BF16), written from scratch.
// Runs on one GPU or tensor-parallel over two DGX Sparks (NCCL over ConnectX). Validation target: the
// reference BF16 model (engine/spec).
//
// Tensor-parallel split (W = 2): attention by head, every routed expert and the shared expert along their
// intermediate dimension, LM head by vocabulary; hyper-connections, router and PLE are replicated. Partial
// outputs are summed in fp32 and rounded once, as the single-GPU arithmetic does.
//
//   qengine score    MODEL_DIR TOKENS_FILE      -> per position: next-token logprob and top-2 (for validation)
//   qengine generate MODEL_DIR TOKENS_FILE N    -> greedy decode of N tokens, prints ids and tok/s
#include <chrono>
#include <csignal>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include <atomic>
#include <thread>
#include <sys/mman.h>

#include <nccl.h>
#include <unistd.h>

#include "blocks.cuh"
#undef PDL_LINE_OFS
#define PDL_LINE_OFS 0
#include "gemm_x12.cuh"
#include "safetensors.hpp"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

constexpr int NL = 40, VOCAB = 248320, MAXT = 8, EOS = 248044;
static int MAXLEN = 262144;  // context capacity per sequence (env QE_MAX_CONTEXT); caches are sized for it
static int NSLOT = 1;        // sequences decoded together (env QE_SLOTS, 1..BMAX); each has its own caches and states
constexpr float EPS = 1e-6f;
constexpr int HC_DI = HC_R + HC;  // packed down + injection outputs per token

static size_t g_dev_bytes = 0;
static int g_rank = 0, g_world = 1;
static ncclComm_t g_comm;
#define NC(x) do { ncclResult_t r_ = (x); if (r_ != ncclSuccess) { fprintf(stderr, "NCCL %s at %s:%d\n", ncclGetErrorString(r_), __FILE__, __LINE__); exit(1); } } while (0)

// Local (per-GPU) sizes
static int KH() { return 16 / g_world; }          // GDN key heads
static int VH() { return 32 / g_world; }          // GDN value heads
static int GCH() { return 4 * KH() * 128; }       // GDN conv channels
static int QH() { return 16 / g_world; }          // attention query heads
static int NKV() { return 2 / g_world; }          // attention KV heads
static int IL() { return 512 / g_world; }         // shared-expert intermediate size (split)
static int KL() { return 8 / g_world; }           // routed experts per token computed here (each GPU holds all experts)
static int VL() { return VOCAB / g_world; }       // vocabulary rows of the LM head

static int g_att_exact = 0;  // QE_ATT_EXACT=1: fp32 probabilities in attention (measurement)
// Short prompt chunks (<= QE_GEMV_ROWS rows) use the decode kernels (GEMV, grouped experts): reading each
// weight a few times beats the tensor-core GEMM at this size.
static int g_gemv_rows = 64;
static int g_parity_rows = 1 << 30;  // QE_PARITY_ROWS: steps of at least this many rows use parity placement
static int g_prompt_parity_rows = 6;  // QE_PROMPT_PARITY_ROWS
// QE_BALANCE_ROWS (default 16, 8 = as before): decode steps of 9..N rows also swap token groups between the GPUs (k_balance_groups16)
static int g_balance_rows = getenv("QE_BALANCE_ROWS") ? std::max(8, std::min(16, atoi(getenv("QE_BALANCE_ROWS")))) : 16;
static bool g_prompt_own = false;     // QE_PROMPT_OWN=1: prompt experts given to GPUs by load instead of parity
static int g_gemm_rows = 16;  // QE_GEMM_ROWS: prompt chunks above this many rows use the tensor-core GEMM for dense matrices
static bool g_balance = true;
static bool g_fuse_up = !getenv("QE_FUSE_UP") || atoi(getenv("QE_FUSE_UP")) != 0;  // HC silu + up + gate mix in one kernel
static bool g_fuse_norm = !getenv("QE_FUSE_NORM") || atoi(getenv("QE_FUSE_NORM")) != 0;  // combine + next HC norm in one kernel  // QE_BALANCE=0: no per-step group swaps (k_balance_groups)
// QE_TRIM=1 (default on since 14/12/2026, QE_TRIM=0 turns it off): a step of one non-prompt segment launches the GDN/PLE state kernels
// with one grid row instead of BMAX (the other rows only returned), and with whole experts the shared SiLU
// activation and the BF16 pack share one launch (k_shared_pack8). Same arithmetic per element.
static bool trim_plan=(getenv("QE_TRIM") ? atoi(getenv("QE_TRIM")) : 1)!=0, trim_active=false;
static bool g_lazy_head = true;   // QE_LAZY_HEAD (default 1 in serve mode, 0 elsewhere): LM head through a low-precision pre-pass and an anchored threshold (blocks.cuh), exact top-k
static int g_lazy_b1 = 4, g_lazy_bk = 6;  // pre-pass bits for k = 1 and for 1 < k <= g_lazy_kmax (QE_LAZY_HEAD=1: 4 and 6, 4: 4 and 4, 6: 6 and 6)
static int g_lazy_kmax = 63;      // QE_LAZY_KMAX (<= 63): a larger top_k, and top-p without top-k, use the full head
static int g_lazy_check = 0;      // QE_LAZY_CHECK=1: also run the full head, abort on any difference (kept values, dropped tokens, selected tokens)
static long g_lazy_stats = 0;     // QE_LAZY_STATS=N: survivor statistics on stderr every N rows
static bool g_lazy_on = false;    // lazy head in use (= g_lazy_head, unless a QE_LAZY_AB schedule switches it between requests)
static float g_lazy_fault = 1.f;  // test only (QE_LAZY_AB mode 2): scales the error bound; < 1 makes the pre-pass unsound, which QE_LAZY_CHECK must catch
// QE_LAZY_MAXROWS (default 8): the lazy head serves only target steps of at most this many rows; larger steps
// (several sequences, measured slower with the lazy head at ~10 rows) take the full head. Both paths give the
// same logits for every token a selection can keep, so the choice changes the speed only. Same on both ranks
// (handshake): the lazy head exchanges its anchors.
static int g_lazy_maxrows = 8;
static bool lazy_rows(int T) { return g_lazy_on && T <= g_lazy_maxrows; }
static bool g_split_attn = true;  // QE_SPLIT_ATTN=0: one block per (head, row) (previous kernel)
static bool g_no_comm = false;  // timing experiment only: skips the exchanges (wrong results)

// A step is replayed as CUDA graph segments separated by exchanges issued directly on the stream:
// NCCL collectives captured inside a graph measured 2-2.5x slower (43 vs 18 us for 8 KB).
struct PfRange { const char* p; size_t n; };
static bool g_inline_rx = getenv("QE_GRAPH_RX") && atoi(getenv("QE_GRAPH_RX"))==1;
static std::vector<uint32_t>* g_capture_rx=nullptr;
struct Segment {
    cudaGraphExec_t exec; float* buf; size_t n;
    std::vector<std::pair<const void*, size_t>> w;  // weights this segment reads (capture time)
    std::vector<uint32_t> packets;
    PfRange* pf = nullptr; int npf = 0;             // device list: the next segment's weights, prefetched during the exchange
    int fmt = 0;                                    // packet format of the exchange (RX_FMT_*)
};
static std::vector<Segment>* g_cap = nullptr;  // non-null while capturing a segmented step
static std::vector<std::pair<const void*, size_t>> g_segw;
static size_t g_pf_bytes = 0;  // QE_PREFETCH_MB (default off: measured no gain on GB10)
static cudaStream_t g_pfs = nullptr; static cudaEvent_t g_pfe = nullptr;

// L2 prefetch of weight ranges (a cache hint only: results do not change).
__global__ void k_l2_prefetch(const PfRange* __restrict__ r, int n) { pdl_enter();
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x, nt = (size_t)gridDim.x * blockDim.x;
    for (int i = 0; i < n; i++) {
        const char* p = r[i].p; const size_t lines = (r[i].n + 127) / 128;
        for (size_t l = tid; l < lines; l += nt) asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(p + l * 128));
    }
}

static int g_segtime = getenv("QE_SEGTIME") ? atoi(getenv("QE_SEGTIME")) : 0;  // diagnosis: per-segment graph and exchange times
static void end_segment(cudaStream_t st, float* buf, size_t n, int fmt = 0) {
    cudaGraph_t g; CK(cudaStreamEndCapture(st, &g));
    if (g_segtime) { size_t nn = 0; CK(cudaGraphGetNodes(g, nullptr, &nn)); fprintf(stderr, "rank %d segment %zu: %zu kernels, exchange %zu floats\n", g_rank, g_cap->size(), nn, buf ? n : 0); }
    cudaGraphExec_t e; CK(cudaGraphInstantiate(&e, g, 0)); CK(cudaGraphDestroy(g));
    g_cap->push_back({e, buf, n, std::move(g_segw)});
    g_cap->back().fmt = fmt;
    g_segw.clear();
}
__global__ void k_add_f32(float* __restrict__ a, const float* __restrict__ b, size_t n) { pdl_enter();
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}
// Sum of the two GPUs' fp32 partials. Default: one exchange with the peer and a local add (one network
// hop instead of the ring's two; measured 25 vs 33 us for 16384 floats). a + b == b + a in fp32, so both
// GPUs hold the same bits, equal to the allreduce's. QE_EXCHANGE=0: ncclAllReduce.
static bool g_exchange = true; static float* g_xbuf = nullptr; static size_t g_xcap = 0;
#include "rdma.cuh"
// fmt: RX_FMT_SUM, or a packed format that only the RDMA exchange carries (whole-expert MoE packets).
static void sum_peer(float* buf, size_t n, cudaStream_t st, int fmt = RX_FMT_SUM) {
    if (g_rx && rx_sum(buf, n, st, fmt)) return;
    if (fmt != RX_FMT_SUM) { fprintf(stderr, "rank %d: FATAL: packed exchange (format %d, %zu floats) without the RDMA path\n", g_rank, fmt, n); _exit(1); }
    if (!g_exchange || g_world != 2) { NC(ncclAllReduce(buf, buf, n, ncclFloat, ncclSum, g_comm, st)); return; }
    if (n > g_xcap) { CK(cudaStreamSynchronize(st)); if (g_xbuf) CK(cudaFree(g_xbuf)); g_xcap = std::max(n, (size_t)1 << 20); CK(cudaMalloc(&g_xbuf, g_xcap * 4)); }
    NC(ncclGroupStart());
    NC(ncclSend(buf, n, ncclFloat, 1 - g_rank, g_comm, st)); NC(ncclRecv(g_xbuf, n, ncclFloat, 1 - g_rank, g_comm, st));
    NC(ncclGroupEnd());
    pdl_launch(k_add_f32, (unsigned)((n + 255) / 256), 256, 0, st, buf, g_xbuf, n);
}
static void allreduce(float* buf, size_t n, cudaStream_t st, int fmt = RX_FMT_SUM) {
    if (g_world == 1 || g_no_comm) return;
    if (g_capture_rx) { capture_rx(buf, n, st, *g_capture_rx, fmt); return; }
    if (g_cap) { KTP("rx"); KTL(); end_segment(st, buf, n, fmt); CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed)); return; }
    sum_peer(buf, n, st, fmt);
}
template <class F> static void capture_segments(std::vector<Segment>& segs, cudaStream_t st, F body, bool one=false) {
    std::vector<uint32_t> packets;
    if(one) g_capture_rx=&packets;
    g_cap = &segs; g_segw.clear(); g_wrec = &g_segw;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
    body();
    end_segment(st, nullptr, 0);
    g_cap = nullptr; g_wrec = nullptr;
    if(one) {
        g_capture_rx=nullptr;
        if(segs.size()!=1 || packets.empty() || packets.size()>256) abort();
        segs[0].packets=std::move(packets);
        return;
    }
    // each exchange prefetches the first g_pf_bytes of weights the next segment reads
    for (size_t i = 0; i + 1 < segs.size(); i++) {
        std::vector<PfRange> r; size_t left = g_pf_bytes;
        for (auto& w : segs[i + 1].w) { if (!left) break; size_t b = std::min(left, w.second); r.push_back({(const char*)w.first, b}); left -= b; }
        if (r.empty() || !segs[i].buf) continue;
        CK(cudaMalloc(&segs[i].pf, r.size() * sizeof(PfRange)));
        CK(cudaMemcpy(segs[i].pf, r.data(), r.size() * sizeof(PfRange), cudaMemcpyHostToDevice));
        segs[i].npf = (int)r.size();
    }
}
static void replay(const std::vector<Segment>& segs, cudaStream_t st) {
    if (g_pf_bytes && !g_pfs) { CK(cudaStreamCreateWithFlags(&g_pfs, cudaStreamNonBlocking)); CK(cudaEventCreateWithFlags(&g_pfe, cudaEventDisableTiming)); }
    if (g_segtime) {  // graph and exchange of each segment timed with events (synchronises at the end)
        static std::vector<cudaEvent_t> ev; static std::map<const void*, std::vector<double>> acc; static std::map<const void*, int> nrep;
        const int K = (int)segs.size();
        while (ev.size() < (size_t)(2 * K + 1)) { cudaEvent_t e; CK(cudaEventCreate(&e)); ev.push_back(e); }
        CK(cudaEventRecord(ev[0], st));
        for (int i = 0; i < K; i++) {
            CK(cudaGraphLaunch(segs[i].exec, st)); CK(cudaEventRecord(ev[2 * i + 1], st));
            if (segs[i].buf) sum_peer(segs[i].buf, segs[i].n, st, segs[i].fmt);
            CK(cudaEventRecord(ev[2 * i + 2], st));
        }
        CK(cudaEventSynchronize(ev[2 * K]));
        auto& a = acc[&segs]; a.resize(2 * K, 0.0);
        for (int i = 0; i < 2 * K; i++) { float t; CK(cudaEventElapsedTime(&t, ev[i], ev[i + 1])); a[i] += t; }
        if (++nrep[&segs] == g_segtime) {
            double gs = 0, xs = 0;
            for (int i = 0; i < K; i++) { gs += a[2 * i]; xs += a[2 * i + 1]; fprintf(stderr, "rank %d seg %d/%d: graph %.3f ms, exchange %.3f ms\n", g_rank, i, K, a[2 * i] / g_segtime, a[2 * i + 1] / g_segtime); }
            fprintf(stderr, "rank %d segments %d: graphs %.3f ms, exchanges %.3f ms per replay\n", g_rank, K, gs / g_segtime, xs / g_segtime);
        }
        return;
    }
    for (const Segment& sg : segs) {
        if(!sg.packets.empty()) submit_rx(sg.packets,st);
        CK(cudaGraphLaunch(sg.exec, st));
        if (sg.npf) CK(cudaEventRecord(g_pfe, st));
        if (sg.buf) sum_peer(sg.buf, sg.n, st, sg.fmt);
        if (sg.npf) { CK(cudaStreamWaitEvent(g_pfs, g_pfe, 0)); k_l2_prefetch<<<24, 256, 0, g_pfs>>>(sg.pf, sg.npf); }
    }
}

// ------------------------------------------------------------------------------------------------
// Weights
// ------------------------------------------------------------------------------------------------
// Load-time accounting (seconds): copies out of the mapped checkpoint (page faults: disk or NFS reads),
// x12 packing on the host, device allocation and copies. Printed once the model is loaded.
static double g_ld_copy = 0, g_ld_pack = 0, g_ld_dev = 0, g_ld_ple = 0;
struct LdTimer { double& acc; std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    ~LdTimer() { acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); } };
// QE_LOAD_THREADS (default 4): host threads packing one matrix (rows split in contiguous ranges; the result,
// escape order included, is the one of the single-threaded loop).
static int g_load_threads = 4;
// QE_LOAD_PREFETCH (default 1): a helper thread reads the next layers' tensors into the page cache
// while the current layer is packed (overlaps NFS or disk reads with packing). Reads only.
struct Prefetch {
    std::thread t; std::atomic<int> cur{-1}; std::atomic<bool> stop{false}; double bytes = 0;
    void start(const st::Checkpoint& ck, const std::string& P, int nl, int ahead) {
        t = std::thread([this, &ck, P, nl, ahead] {
            volatile uint8_t sink = 0;
            for (int l = 0; l < nl && !stop; l++) {
                while (!stop && cur.load() < l - ahead) std::this_thread::sleep_for(std::chrono::milliseconds(5));
                const std::string pre = P + "layers." + std::to_string(l) + ".";
                for (auto it = ck.all().lower_bound(pre); it != ck.all().end() && it->first.compare(0, pre.size(), pre) == 0 && !stop; ++it) {
                    if (it->first.find("ple_embedding") != std::string::npos) continue;  // n-gram tables: only local heads, read later
                    const uintptr_t a = (uintptr_t)it->second.data & ~(uintptr_t)4095, e = (uintptr_t)it->second.data + it->second.nbytes;
                    madvise((void*)a, e - a, MADV_WILLNEED);
                    for (uintptr_t q = a; q < e && !stop; q += 4096) sink += *(const volatile uint8_t*)q;
                    bytes += (double)(e - a);
                }
            }
            (void)sink;
        });
    }
    void finish() { stop = true; if (t.joinable()) t.join(); }
};
static bf16* upload(const st::Tensor& t) {
    if (t.dtype != "BF16") { fprintf(stderr, "expected BF16\n"); exit(1); }
    void* p; CK(cudaMalloc(&p, t.nbytes)); CK(cudaMemcpy(p, t.data, t.nbytes, cudaMemcpyHostToDevice));
    g_dev_bytes += t.nbytes;
    return (bf16*)p;
}
// A host copy of a (sliced) bf16 matrix [rows][K], packed to the x12 format on upload.
struct HostMat { std::vector<uint16_t> d; int64_t rows = 0, K = 0; };

static HostMat host_mat(const st::Tensor& t) {
    if (t.dtype != "BF16") { fprintf(stderr, "expected BF16\n"); exit(1); }
    LdTimer lt{g_ld_copy};
    HostMat m; m.K = t.shape.back(); m.rows = t.numel() / m.K;
    m.d.resize((size_t)m.rows * m.K); memcpy(m.d.data(), t.data, t.nbytes);
    return m;
}
// Rows [a, a+n) of every range of the leading dimension (the tensor viewed as [rows][row_elems]).
static HostMat host_rows(const st::Tensor& t, const std::vector<std::pair<int64_t, int64_t>>& ranges, int64_t rows) {
    if (t.dtype != "BF16") { fprintf(stderr, "expected BF16\n"); exit(1); }
    LdTimer lt{g_ld_copy};
    int64_t row_elems = t.numel() / rows, total = 0;
    for (auto& r : ranges) total += r.second;
    HostMat m; m.K = t.shape.back(); m.rows = total * row_elems / m.K;
    m.d.resize((size_t)total * row_elems);
    size_t o = 0;
    for (auto& r : ranges) { memcpy(m.d.data() + o, (const uint16_t*)t.data + r.first * row_elems, r.second * row_elems * 2); o += r.second * row_elems; }
    return m;
}
static HostMat host_rows(const st::Tensor& t, int64_t a, int64_t n) { return host_rows(t, {{a, n}}, t.shape[0]); }
// Columns [c0, c0+nc) of the last dimension (all leading dimensions flattened into rows).
static HostMat host_cols(const st::Tensor& t, int64_t c0, int64_t nc) {
    LdTimer lt{g_ld_copy};
    int64_t K = t.shape.back(), rows = t.numel() / K;
    HostMat m; m.K = nc; m.rows = rows; m.d.resize((size_t)rows * nc);
    const uint16_t* src = (const uint16_t*)t.data;
    for (int64_t r = 0; r < rows; r++) memcpy(&m.d[(size_t)r * nc], src + r * K + c0, nc * 2);
    return m;
}
static HostMat vcat(HostMat a, const HostMat& b) {  // stack rows
    if (a.K != b.K) { fprintf(stderr, "vcat: K mismatch\n"); exit(1); }
    a.d.insert(a.d.end(), b.d.begin(), b.d.end()); a.rows += b.rows; return a;
}
static bf16* dev(const HostMat& m) {
    void* p; CK(cudaMalloc(&p, m.d.size() * 2)); CK(cudaMemcpy(p, m.d.data(), m.d.size() * 2, cudaMemcpyHostToDevice));
    g_dev_bytes += m.d.size() * 2;
    return (bf16*)p;
}

// Draft-only 4-bit copy of a matrix: symmetric per 32 columns, nibble = round(w / scale) + 8, scale = max|w| / 7.
static Q4W quant4(const HostMat& m, std::vector<float>* resid = nullptr) {
    const int64_t R = m.rows, K = m.K;
    std::vector<uint8_t> q((size_t)R * K / 2);
    if (resid) resid->assign(R, 0.f);
    std::vector<uint16_t> sc((size_t)R * K / 32);
    auto f = [](uint16_t b) { uint32_t u = (uint32_t)b << 16; float x; memcpy(&x, &u, 4); return x; };
    auto tob = [](float x) { uint32_t u; memcpy(&u, &x, 4); u += 0x7FFF + ((u >> 16) & 1); return (uint16_t)(u >> 16); };
    for (int64_t r = 0; r < R; r++) {
        double e2 = 0;
        for (int64_t g = 0; g < K / 32; g++) {
            const uint16_t* w = &m.d[(size_t)r * K + g * 32];
            float mx = 0.f; for (int j = 0; j < 32; j++) mx = std::max(mx, std::fabs(f(w[j])));
            uint16_t sb = tob(mx / 7.f); float s = f(sb);
            sc[(size_t)r * (K / 32) + g] = sb;
            for (int j = 0; j < 32; j++) {
                int n = s > 0 ? (int)std::lrint(f(w[j]) / s) : 0; n = std::min(7, std::max(-8, n)) + 8;
                double e = (double)f(w[j]) - (double)s * (n - 8); e2 += e * e;
                size_t i = (size_t)r * K + g * 32 + j;
                q[i / 2] |= (uint8_t)(n << (4 * (i & 1)));
            }
        }
        if (resid) (*resid)[r] = (float)std::sqrt(e2);
    }
    Q4W w{};
    void *a, *b;
    CK(cudaMalloc(&a, q.size())); CK(cudaMemcpy(a, q.data(), q.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&b, sc.size() * 2)); CK(cudaMemcpy(b, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice));
    g_dev_bytes += q.size() + sc.size() * 2;
    w.q = (const uint8_t*)a; w.sc = (const bf16*)b; w.rows = (int)R; w.K = (int)K;
    if (resid) for (auto& v : *resid) v = std::nextafter(v * 1.0001f, INFINITY);  // residual L2 norm, rounded up
    return w;
}
// 6-bit copy of a matrix (pre-pass of the lazy LM head; layout: Q6W in blocks.cuh). resid as quant4.
static Q6W quant6(const HostMat& m, std::vector<float>* resid) {
    const int64_t R = m.rows, K = m.K, G = K / 32;
    std::vector<uint64_t> q((size_t)R * G * 3, 0);
    std::vector<uint16_t> sc((size_t)R * G);
    resid->assign(R, 0.f);
    auto f = [](uint16_t b) { uint32_t u = (uint32_t)b << 16; float x; memcpy(&x, &u, 4); return x; };
    auto tob = [](float x) { uint32_t u; memcpy(&u, &x, 4); u += 0x7FFF + ((u >> 16) & 1); return (uint16_t)(u >> 16); };
    for (int64_t r = 0; r < R; r++) {
        double e2 = 0;
        for (int64_t g = 0; g < G; g++) {
            const uint16_t* w = &m.d[(size_t)r * K + g * 32];
            float mx = 0.f; for (int j = 0; j < 32; j++) mx = std::max(mx, std::fabs(f(w[j])));
            uint16_t sb = tob(mx / 31.f); float s = f(sb);
            sc[(size_t)r * G + g] = sb;
            uint64_t* o = &q[((size_t)r * G + g) * 3];
            for (int j = 0; j < 32; j++) {
                int n = s > 0 ? (int)std::lrint(f(w[j]) / s) : 0; n = std::min(31, std::max(-32, n));
                double e = (double)f(w[j]) - (double)s * n; e2 += e * e;
                const uint64_t u = (uint64_t)(n + 32);
                if (j < 30) o[j / 10] |= u << (6 * (j % 10));
                else { const uint64_t v = u << (6 * (j - 30)); o[0] |= (v & 15) << 60; o[1] |= ((v >> 4) & 15) << 60; o[2] |= ((v >> 8) & 15) << 60; }
            }
        }
        (*resid)[r] = std::nextafter((float)std::sqrt(e2) * 1.0001f, INFINITY);
    }
    Q6W w{};
    void *a, *b;
    CK(cudaMalloc(&a, q.size() * 8)); CK(cudaMemcpy(a, q.data(), q.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&b, sc.size() * 2)); CK(cudaMemcpy(b, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice));
    g_dev_bytes += q.size() * 8 + sc.size() * 2;
    w.q = (const unsigned long long*)a; w.sc = (const bf16*)b; w.rows = (int)R; w.K = (int)K;
    return w;
}
// e[r] of the lazy head's survivor test (k_head_survive): |full - approx| <= e[r] * |x| for the fp32 values the
// kernels compute, x being the bf16 input row, w the head row, w^ its low-precision copy (u = 2^-24, g(n) = n u / (1 - n u)):
//   in exact arithmetic |w.x - w^.x| <= |w - w^| |x| (Cauchy-Schwarz; resid = |w - w^| rounded up);
//   k_pgemv / k_head_exact: per lane an fma chain of at most 64 + 64 terms (64 weights; escapes: a row has at most
//   K = 2048, 64 per lane), then 5 additions of the warp reduction: |full - w.x| <= g(133) sum |w_i x_i| <= g(133) |w| |x|;
//   k_q4_rows / k_q6_rows: 32 fma per group of columns, 2 groups per lane, 5 additions: |approx - w^.x| <= g(39) |w^| |x|,
//   with |w^| <= |w| + resid;
//   the test fl(e * fl(xn * 1.0001) + approx): two roundings, at most 3 u (|w^| + e) |x|; xn (k_rownorm, fp32) is within
//   2e-6 of |x| in relative terms, which its factor 1.0001 covers.
// e = resid + 2^-15 (2 |w| + resid) (2^-15 = 512 u) covers the sum of these terms more than twice; 1e-30 for underflows.
static float* lazy_bound(const std::vector<float>& resid, const std::vector<double>& wn) {
    std::vector<float> e(resid.size());
    for (size_t i = 0; i < e.size(); i++) {
        const double v = (double)resid[i] + std::ldexp(1.0, -15) * (2 * wn[i] + resid[i]) + 1e-30;
        e[i] = std::nextafter((float)v, INFINITY);
    }
    float* d; CK(cudaMalloc(&d, e.size() * 4)); CK(cudaMemcpy(d, e.data(), e.size() * 4, cudaMemcpyHostToDevice));
    g_dev_bytes += e.size() * 4;
    return d;
}

static size_t g_x12_escapes = 0, g_x12_weights = 0;
static bool g_load_sum = false; static uint64_t g_load_hash = 14695981039346656037ull; static uint64_t g_ple_hash = 14695981039346656037ull;
static PW pack(const HostMat& m) {
    if (m.K % 8 || m.K > 65535) { fprintf(stderr, "pack: unsupported K %lld\n", (long long)m.K); exit(1); }
    const size_t n = m.d.size();
    std::vector<uint8_t> sm(n), nb(n / 2, 0);
    std::vector<int> rp(m.rows + 1, 0);
    std::vector<uint32_t> es;
    int base = 0;
    {
    LdTimer lt{g_ld_pack};
    // rows split in P contiguous ranges (K is even: a row never shares an nb byte with the next one)
    const int P = (int)std::max<int64_t>(1, std::min<int64_t>({(int64_t)g_load_threads, m.rows, (int64_t)(n >> 20) + 1}));
    auto range = [&](int p) { return std::make_pair(m.rows * p / P, m.rows * (p + 1) / P); };
    auto par = [&](auto f) { std::vector<std::thread> th; for (int p = 1; p < P; p++) th.emplace_back(f, p); f(0); for (auto& x : th) x.join(); };
    // exponent window of 15 values holding the most weights
    std::vector<std::vector<size_t>> hp(P, std::vector<size_t>(256, 0));
    par([&](int p) { auto [r0, r1] = range(p); auto& h = hp[p]; for (size_t i = (size_t)r0 * m.K; i < (size_t)r1 * m.K; i++) h[(m.d[i] >> 7) & 0xFF]++; });
    std::vector<size_t> hist(256, 0);
    for (auto& h : hp) for (int b = 0; b < 256; b++) hist[b] += h[b];
    size_t best = 0;
    for (int b = 0; b + 15 <= 256; b++) { size_t c = 0; for (int j = 0; j < 15; j++) c += hist[b + j]; if (c > best) { best = c; base = b; } }
    std::vector<std::vector<uint32_t>> ep(P);
    par([&](int p) {
        auto [r0, r1] = range(p); auto& el = ep[p];
        for (int64_t r = r0; r < r1; r++) {
            rp[r] = (int)el.size();  // local offset, made global below
            for (int64_t c = 0; c < m.K; c++) {
                size_t i = (size_t)r * m.K + c;
                uint16_t v = m.d[i];
                int e = (v >> 7) & 0xFF;
                uint32_t code;
                if (e >= base && e < base + 15) { code = e - base; sm[i] = (uint8_t)(((v >> 8) & 0x80) | (v & 0x7F)); }
                else { code = 15; sm[i] = 0; if ((v & 0x7FFF) != 0) el.push_back((uint32_t)c << 16 | v); }  // +-0 needs no correction
                nb[i / 2] |= (uint8_t)(code << (4 * (i & 1)));
            }
        }
    });
    size_t off = 0;
    for (int p = 0; p < P; p++) {
        auto [r0, r1] = range(p);
        for (int64_t r = r0; r < r1; r++) rp[r] += (int)off;
        es.insert(es.end(), ep[p].begin(), ep[p].end()); off += ep[p].size();
    }
    rp[m.rows] = (int)es.size();
    g_x12_escapes += es.size(); g_x12_weights += n;
    // QE_LOAD_SUM=1: checksum of the packed bytes (to compare loads with different thread counts)
    if (g_load_sum) {
        auto mix = [](uint64_t h, const void* p, size_t b) { const uint8_t* q = (const uint8_t*)p; for (size_t i = 0; i < b; i++) h = (h ^ q[i]) * 1099511628211ull; return h; };
        uint64_t h = g_load_hash; h = mix(h, sm.data(), n); h = mix(h, nb.data(), n / 2); h = mix(h, rp.data(), rp.size() * 4); h = mix(h, es.data(), es.size() * 4); h = mix(h, &base, 4);
        g_load_hash = h;
    }
    }
    LdTimer lt2{g_ld_dev};
    PW w{};
    void *a, *b, *c, *d;
    CK(cudaMalloc(&a, n)); CK(cudaMemcpy(a, sm.data(), n, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&b, n / 2)); CK(cudaMemcpy(b, nb.data(), n / 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&c, rp.size() * 4)); CK(cudaMemcpy(c, rp.data(), rp.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d, std::max<size_t>(es.size(), 1) * 4)); if (!es.empty()) CK(cudaMemcpy(d, es.data(), es.size() * 4, cudaMemcpyHostToDevice));
    g_dev_bytes += n + n / 2 + rp.size() * 4 + es.size() * 4;
    w.sm = (const uint8_t*)a; w.nb = (const uint8_t*)b; w.rp = (const int*)c; w.es = (const uint32_t*)d;
    w.base = base; w.rows = (int)m.rows; w.K = (int)m.K;
    return w;
}

static float* upload_f32(const st::Tensor& t, int64_t a = 0, int64_t n = -1) {  // bf16 or f32 vector slice -> f32
    if (n < 0) n = t.numel();
    std::vector<float> h(n);
    if (t.dtype == "BF16") {
        const uint16_t* s = (const uint16_t*)t.data;
        for (size_t i = 0; i < h.size(); i++) { uint32_t u = (uint32_t)s[a + i] << 16; memcpy(&h[i], &u, 4); }
    } else if (t.dtype == "F32") memcpy(h.data(), (const float*)t.data + a, h.size() * 4);
    else { fprintf(stderr, "unexpected dtype %s\n", t.dtype.c_str()); exit(1); }
    float* p; CK(cudaMalloc(&p, h.size() * 4)); CK(cudaMemcpy(p, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    return p;
}

// down = [W_down (256 rows); W_inj (4 rows)] packed when the module has an injection (one GEMV).
struct HCW { bf16* norm; PW down, up; bool inj; };
struct LayerW {
    bool full;
    HCW ahc, mhc;
    // GDN
    PW gin, out; bf16 *conv, *gnorm; float *A_log, *dt_bias;  // gin = [qkv; z; a; b] (one GEMV)
    // QSA
    PW qvk, o; bf16 *qn, *kn;  // qvk = [q; v; k; indexer q (4 heads) and key] (one GEMV; every GPU holds the whole indexer)
    bf16 *iqn, *ikn;           // indexer q/k norms
    // MoE
    PW router, gu, down, sgu, sdown;  // sgu = [shared gate; shared up; shared-expert gate (1 row)]
};
struct PLEW {
    PW key, val; bf16 *nk, *nq, *nc, *conv;
    int64_t mult[3], sizes[16], offs[16];
    std::vector<const uint16_t*> shards;  // host mmap, 128 x [1250028][128]
    int64_t shard_rows;
    // This GPU's n-gram heads [h0, h0+NHL), resident on the device: rows of head h at dtab + hbase[h]*128.
    bf16* dtab = nullptr; int h0 = 0, NHL = 16; int64_t hbase[16] = {};
};
struct MTPW { PW fc_e, fc_h; bf16 *ne, *nh; LayerW L; HCW final_hc; Q4W head;
    Q4W hot{}; int* hot_map = nullptr;  // QE_MTP_HOT: the head's rows of the hot vocabulary (same 4-bit values) and their local row ids
};
// QE_MTP_HOT (default: data/mtp_hot64.txt next to the binary, when present; QE_MTP_HOT=0 turns it off; QE_MTP_HOT=FILE
// another list): the MTP draft head computes only the logits of the listed token ids (one id per line, the 65.6k most
// frequent ids of a public corpus, tools/mtp_hot_list.py); every other draft logit is -inf. Drafts only: the target
// and its sampling are unchanged, so outputs are exactly the same; only acceptance and speed change (14/12/2026: +2-3%
// on French and English prose and on code). g_mtp_hot_on can be switched by QE_FUSE_AB (bit 3, test only).
static std::string mtp_hot_path() {
    if (const char* e = getenv("QE_MTP_HOT")) return (!*e || !strcmp(e, "0")) ? std::string() : std::string(e);
    char b[4096]; const ssize_t n = readlink("/proc/self/exe", b, sizeof b - 1);
    if (n <= 0) return std::string();
    b[n] = 0; std::string d(b); d = d.substr(0, d.rfind('/'));
    const std::string p = d + "/data/mtp_hot64.txt";
    return access(p.c_str(), R_OK) == 0 ? p : std::string();
}
static bool g_mtp_hot_on = !mtp_hot_path().empty();
struct Model {
    bf16* embed; PW lm_head;
    float* lm_rn = nullptr;  // per local vocabulary row: error bound of the 4-bit copy mtp.head (lazy_bound)
    Q6W head6{}; float* lm_rn6 = nullptr;  // 6-bit copy and its bound (lazy head, top-k requests)
    HCW final_hc;
    LayerW L[NL];
    MTPW mtp;
    PLEW ple;
};

static HCW load_hc(const st::Checkpoint& ck, const std::string& p, bool inj) {
    HCW h{};
    h.norm = upload(ck.get(p + ".hc_norm.weight"));
    h.up = pack(host_mat(ck.get(p + ".input_mix_weight_up.weight")));
    h.inj = inj;
    HostMat d = host_mat(ck.get(p + ".input_mix_weight_down.weight"));
    h.down = pack(inj ? vcat(d, host_mat(ck.get(p + ".block_inject_weight.weight"))) : d);
    return h;
}

static void load_i64(const st::Tensor& t, int64_t* dst, int n) {
    if (t.dtype != "I64" || t.numel() != n) { fprintf(stderr, "bad int64 tensor\n"); exit(1); }
    memcpy(dst, t.data, n * 8);
}

static LayerW load_layer(const st::Checkpoint& ck, const std::string& p, bool full) {
        LayerW w{};
        w.full = full;
        w.ahc = load_hc(ck, p + "attn_hyper_connection", true);
        w.mhc = load_hc(ck, p + "mlp_hyper_connection", true);
        const int r = g_rank;
        if (w.full) {
            // q_proj rows are [q0 g0 q1 g1 ...] (512 per head); this GPU takes heads [r*QH, (r+1)*QH)
            w.qvk = pack(vcat(vcat(vcat(host_rows(ck.get(p + "self_attn.q_proj.weight"), (int64_t)r * QH() * 512, QH() * 512),
                                   host_rows(ck.get(p + "self_attn.v_proj.weight"), (int64_t)r * NKV() * 256, NKV() * 256)),
                              host_rows(ck.get(p + "self_attn.k_proj.weight"), (int64_t)r * NKV() * 256, NKV() * 256)),
                         host_mat(ck.get(p + "self_attn.indexer.index_qk_proj.weight"))));
            w.o = pack(host_cols(ck.get(p + "self_attn.o_proj.weight"), (int64_t)r * QH() * 256, QH() * 256));
            w.qn = upload(ck.get(p + "self_attn.q_norm.weight"));
            w.iqn = upload(ck.get(p + "self_attn.indexer.q_layernorm.weight"));
            w.ikn = upload(ck.get(p + "self_attn.indexer.k_layernorm.weight"));
            w.kn = upload(ck.get(p + "self_attn.k_norm.weight"));
        } else {
            // qkv rows: q (16x128) | k (16x128) | v (32x128); this GPU takes key heads [r*KH, ..) and
            // value heads [r*VH, ..), which keeps every value head with its key head (h -> h/2).
            const int64_t kq = (int64_t)r * KH() * 128, nk = KH() * 128, vq = (int64_t)r * VH() * 128, nv = VH() * 128;
            std::vector<std::pair<int64_t, int64_t>> qkv_rows = {{kq, nk}, {2048 + kq, nk}, {4096 + vq, nv}};
            HostMat gin = host_rows(ck.get(p + "linear_attn.in_proj_qkv.weight"), qkv_rows, 8192);
            w.conv = dev(host_rows(ck.get(p + "linear_attn.conv1d.weight"), qkv_rows, 8192));
            gin = vcat(gin, host_rows(ck.get(p + "linear_attn.in_proj_z.weight"), vq, nv));
            gin = vcat(gin, host_rows(ck.get(p + "linear_attn.in_proj_a.weight"), (int64_t)r * VH(), VH()));
            gin = vcat(gin, host_rows(ck.get(p + "linear_attn.in_proj_b.weight"), (int64_t)r * VH(), VH()));
            w.gin = pack(gin);
            w.gnorm = upload(ck.get(p + "linear_attn.norm.weight"));
            w.out = pack(host_cols(ck.get(p + "linear_attn.out_proj.weight"), vq, nv));
            w.A_log = upload_f32(ck.get(p + "linear_attn.A_log"), (int64_t)r * VH(), VH());
            w.dt_bias = upload_f32(ck.get(p + "linear_attn.dt_bias"), (int64_t)r * VH(), VH());
        }
        w.router = pack(host_mat(ck.get(p + "mlp.gate.weight")));
        // routed experts: every GPU holds all of them and computes KL of each token's 8 (whole experts),
        // so the exchange carries one partial sum per token instead of one vector per expert
        w.gu = pack(host_mat(ck.get(p + "mlp.experts.gate_up_proj")));
        w.down = pack(host_mat(ck.get(p + "mlp.experts.down_proj")));
        w.sgu = pack(vcat(vcat(host_rows(ck.get(p + "mlp.shared_expert.gate_proj.weight"), (int64_t)r * IL(), IL()),
                               host_rows(ck.get(p + "mlp.shared_expert.up_proj.weight"), (int64_t)r * IL(), IL())),
                          host_mat(ck.get(p + "mlp.shared_expert_gate.weight"))));
        w.sdown = pack(host_cols(ck.get(p + "mlp.shared_expert.down_proj.weight"), (int64_t)r * IL(), IL()));
        return w;
}

static Model load_model(const st::Checkpoint& ck) {
    Model m{};
    const std::string P = "model.language_model.";
    m.embed = upload(ck.get(P + "embed_tokens.weight"));
    m.lm_head = pack(host_rows(ck.get("lm_head.weight"), (int64_t)g_rank * VL(), VL()));
    m.final_hc = load_hc(ck, P + "hyper_connection_mixer", false);
    Prefetch pf;
    if (!getenv("QE_LOAD_PREFETCH") || atoi(getenv("QE_LOAD_PREFETCH")) != 0) pf.start(ck, P, NL, 2);
    for (int l = 0; l < NL; l++) {
        pf.cur = l;
        m.L[l] = load_layer(ck, P + "layers." + std::to_string(l) + ".", l % 4 == 3);
        fprintf(stderr, "\rlayer %d loaded (%.1f GB)", l, g_dev_bytes / 1e9);
    }
    pf.finish();
    if (pf.bytes > 0) fprintf(stderr, "rank %d: prefetched %.1f GB of layer tensors\n", g_rank, pf.bytes / 1e9);
    // MTP head: one full-attention layer (no PLE), its own final mixer, the main embedding and LM head
    m.mtp.L = load_layer(ck, "mtp.layers.0.", true);
    m.mtp.final_hc = load_hc(ck, "mtp.hyper_connection_mixer", false);
    m.mtp.fc_e = pack(host_mat(ck.get("mtp.fc_embedding.weight")));
    m.mtp.fc_h = pack(host_mat(ck.get("mtp.fc_hidden.weight")));
    m.mtp.ne = upload(ck.get("mtp.pre_fc_norm_embedding.weight"));
    m.mtp.nh = upload(ck.get("mtp.pre_fc_norm_hidden.weight"));
    {
        const HostMat hm = host_rows(ck.get("lm_head.weight"), (int64_t)g_rank * VL(), VL());
        std::vector<float> rn;
        m.mtp.head = quant4(hm, &rn);
        const std::string hps = mtp_hot_path();
        if (!hps.empty()) { const char* hp = hps.c_str();
            std::vector<int> loc; std::ifstream hf(hp); long id;
            while (hf >> id) if (id >= (long)g_rank * VL() && id < (long)(g_rank + 1) * VL()) loc.push_back((int)(id - (long)g_rank * VL()));
            std::sort(loc.begin(), loc.end()); loc.erase(std::unique(loc.begin(), loc.end()), loc.end());
            if (loc.empty()) loc.push_back(0);
            HostMat sub; sub.rows = (int64_t)loc.size(); sub.K = hm.K; sub.d.resize((size_t)sub.rows * sub.K);
            for (size_t i = 0; i < loc.size(); i++) memcpy(&sub.d[i * sub.K], &hm.d[(size_t)loc[i] * hm.K], sub.K * 2);
            m.mtp.hot = quant4(sub);  // per-row quantisation: the same 4-bit rows as the full copy
            CK(cudaMalloc(&m.mtp.hot_map, loc.size() * 4)); CK(cudaMemcpy(m.mtp.hot_map, loc.data(), loc.size() * 4, cudaMemcpyHostToDevice));
            fprintf(stderr, "rank %d: QE_MTP_HOT %s: %zu of %d local head rows\n", g_rank, hp, loc.size(), VL());
        }
        if (g_lazy_head) {
            std::vector<double> wn(hm.rows);
            auto f = [](uint16_t b) { uint32_t u = (uint32_t)b << 16; float x; memcpy(&x, &u, 4); return x; };
            for (int64_t r = 0; r < hm.rows; r++) { double a = 0; for (int64_t j = 0; j < hm.K; j++) { double v = f(hm.d[(size_t)r * hm.K + j]); a += v * v; } wn[r] = std::sqrt(a) * 1.000001; }
            m.lm_rn = lazy_bound(rn, wn);
            if (g_lazy_b1 == 6 || g_lazy_bk == 6) { std::vector<float> r6; m.head6 = quant6(hm, &r6); m.lm_rn6 = lazy_bound(r6, wn); }
        }
    }
    fprintf(stderr, "\n");
    std::string pp = P + "layers.1.ple.";
    PLEW& e = m.ple;
    e.key = pack(host_mat(ck.get(pp + "key_proj.weight")));
    e.val = pack(host_mat(ck.get(pp + "value_proj.weight")));
    e.nk = upload(ck.get(pp + "norm_key.weight"));
    e.nq = upload(ck.get(pp + "norm_query.weight"));
    e.nc = upload(ck.get(pp + "norm_conv.weight"));
    e.conv = upload(ck.get(pp + "conv1d.weight"));
    load_i64(ck.get(pp + "ple_embedding.layer_multipliers"), e.mult, 3);
    load_i64(ck.get(pp + "ple_embedding.ngram_heads_vocab_sizes"), e.sizes, 16);
    load_i64(ck.get(pp + "ple_embedding.ngram_heads_offsets"), e.offs, 16);
    for (int i = 0; i < 128; i++) {
        const st::Tensor& t = ck.get(pp + "ple_embedding.ngram_embedding.shard_" + std::to_string(i) + ".weight");
        e.shards.push_back((const uint16_t*)t.data);
        e.shard_rows = t.shape[0];
    }
    // local heads to device memory (the worker reads the model over NFS: no table access while decoding)
    e.NHL = 16 / g_world; e.h0 = g_rank * e.NHL;
    int64_t rows = 0;
    for (int h = e.h0; h < e.h0 + e.NHL; h++) { e.hbase[h] = rows; rows += e.sizes[h]; }
    CK(cudaMalloc(&e.dtab, (size_t)rows * 256)); g_dev_bytes += (size_t)rows * 256;
    {
        LdTimer lt{g_ld_ple};
        const int64_t CH = 1 << 20;  // rows per staging copy (256 MB)
        std::vector<uint16_t> stage((size_t)CH * 128);
        for (int h = e.h0; h < e.h0 + e.NHL; h++)
            for (int64_t r0 = 0; r0 < e.sizes[h]; r0 += CH) {
                int64_t n = std::min(CH, e.sizes[h] - r0);
                // rows split between QE_LOAD_THREADS threads (parallel reads: NFS on the worker)
                const int P = std::max(1, g_load_threads);
                std::vector<std::thread> th;
                auto part = [&](int p) {
                    for (int64_t i = n * p / P, i1 = n * (p + 1) / P; i < i1; ) {  // contiguous runs inside one shard
                        int64_t id = e.offs[h] + r0 + i, sh = id / e.shard_rows, off = id % e.shard_rows;
                        int64_t run = std::min(i1 - i, e.shard_rows - off);
                        memcpy(&stage[(size_t)i * 128], e.shards[sh] + off * 128, run * 256);
                        i += run;
                    }
                };
                for (int p = 1; p < P; p++) th.emplace_back(part, p);
                part(0); for (auto& x : th) x.join();
                if (g_load_sum) { const uint64_t* q = (const uint64_t*)stage.data(); for (size_t i = 0; i < (size_t)n * 32; i++) g_ple_hash = (g_ple_hash ^ q[i]) * 1099511628211ull; }
                CK(cudaMemcpy(e.dtab + (size_t)(e.hbase[h] + r0) * 128, stage.data(), n * 256, cudaMemcpyHostToDevice));
            }
        fprintf(stderr, "rank %d: PLE heads %d-%d on device (%.1f GB)\n", g_rank, e.h0, e.h0 + e.NHL - 1, rows * 256 / 1e9);
    }
    return m;
}

// ------------------------------------------------------------------------------------------------
// Per-sequence state and scratch buffers
// ------------------------------------------------------------------------------------------------
struct State {
    bf16* kv[NL + 1] = {};        // full-attention layers (and the MTP layer at index NL): [MAXLEN][local KV heads][K|V 512]
    bf16* kraw[NL + 1] = {};      // indexer raw keys [MAXLEN][128]
    bf16* kc[NL + 1] = {};        // indexer compressed keys [MAXLEN/4][128]
    float* gdn[NL] = {};          // [VH][128][128]
    bf16* gconv[NL] = {};         // [3][C]
    bf16* ple_hist = nullptr;     // [9][8192]
    // snapshots after each token t < T-1 of a step, to roll back rejected speculative tokens
    float* gdn_snap[NL] = {};     // [SNAPS][VH][128][128]
    bf16* gconv_snap[NL] = {};    // [SNAPS][3][C]
    bf16* ple_snap = nullptr;     // [SNAPS][9][8192]
    // every buffer above holds NSLOT sequences (slot-major; caches: NSLOT*MAXLEN rows)
    std::vector<std::vector<int>> tokens;  // committed tokens per slot
    int cur = 0;                  // slot used by the single-sequence entry points
    std::vector<int> src;         // per slot: -1 = recurrent states in the main buffers, k = in snapshot k (after a rollback)
};
// One sequence's rows in a step: slot, tokens, and their first position (-1: after the slot's committed tokens).
struct SegIn { int slot; const int* toks; int n; int pos0 = -1; };
struct Scratch {
    bf16 *S, *xn, *d, *inj, *low, *g, *u, *a, *qkv, *xc, *z, *ab, *bb, *o, *y, *gate, *qbuf, *attn, *zs, *act, *shared, *gam, *routed;
    bf16* gam_p = nullptr; int ld_gam = 1;
    float* ex = nullptr;  // MoE sums [t][2][H] (routed, shared) of the last moe() call  // shared-expert gate logit (inside the merged shared GEMV output)
    bf16 *pk, *pv, *pgated, *pcin, *pemb, *pout;
    bf16 *me, *men, *mhn, *mE, *mhin;  // MTP: embedding, its norm, hidden norm, fc_embedding output, hidden input
    int64_t *h_pid, *pid;  // PLE local row ids (pinned host staging, device)
    bf16 *pemb_loc, *pemb_all;
    float *rlog, *wts, *ybuf, *logits, *glog, *af, *amax, *gmax;
    int *ids, *eids, *pos, *h_ids, *h_pos;  // h_*: pinned host staging
    bf16* rope;
    bf16 *iq, *iqr;   // indexer projection [T][640], roped queries [T][4][128]
    float* isc;       // indexer scores [T][MAXLEN/4]
    int* isel;        // selected blocks [T][512]
    int T = MAXT;     // rows this scratch holds
    int logit_rows = MAXT;  // logits rows held (a prompt chunk usually needs only its last row)
    bool prompt = false;    // prompt chunks: tensor-core GEMMs, no graphs, no snapshots
    int *seg, *h_seg;       // [BMAX][3]: first row, rows, slot, then [BMAX] state source (device, pinned host)
    int* cseg;              // MTP after compaction: segment b = row b (one row each)
    int nseg = 1;           // segments of the current MTP call
    int *slot, *h_slot;     // per row: state slot
    int* mgrp;              // expert groups of a step (k_moe_group)
    float* apart;           // split attention partials [T][QH][ATT_MAXP][258]
    // lazy LM head: final-norm row norms; list of (token, mask of rows) and its count; anchors' exact logits of
    // every rank [W][rows][m]; threshold and survivors per row (device, pinned host); full-head rows (QE_LAZY_CHECK)
    float *xnorm, *xa, *thr, *chk = nullptr; int *uidx, *ucount, *nsurv, *h_nsurv, *bad; unsigned* umask;
    bool lazy = false;                // logits rows are not computed until refine()
    std::vector<char> refined;        // per row (host)
    bf16* aux = nullptr;              // block inputs of the QE_AUX_LAYERS layers [2][T][H] (draft-head features)
};
static int g_aux_l[2] = {-1, -1};  // QE_AUX_LAYERS=a,b: keep the input of layers a and b's attention blocks

// fp32 GEMM output -> bf16 (rounded once, as the GEMV kernels do), with output stride
__global__ void k_f2b_rows(const float* __restrict__ in, int n, bf16* __restrict__ out, int ldo) { pdl_enter();
    int t = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        out[(size_t)t * ldo + i] = f2b(in[(size_t)t * n + i]);
}
static float* g_gemm_tmp = nullptr; static size_t g_gemm_tmp_n = 0;
// QE_GEMM_F2B=0: bf16-output prompt GEMMs add the escapes and round in two passes (finish_dense, k_f2b_rows) as before
static bool g_gemm_f2b = !getenv("QE_GEMM_F2B") || atoi(getenv("QE_GEMM_F2B")) != 0;
template <typename OutT> void x12_gemm_any(const PW& W, const bf16* x, int ldx, OutT* y, int ldy, int M, cudaStream_t s) {
    for (int m0 = 0; m0 < M; m0 += 1024) {
        int Mc = std::min(1024, M - m0);
        if constexpr (sizeof(OutT) == 4) x12_gemm(W, x + (size_t)m0 * ldx, ldx, Mc, (float*)y + (size_t)m0 * ldy, ldy, s);
        else {
            size_t need = (size_t)Mc * W.rows;
            if (need > g_gemm_tmp_n) { if (g_gemm_tmp) CK(cudaFree(g_gemm_tmp)); CK(cudaMalloc(&g_gemm_tmp, need * 4)); g_gemm_tmp_n = need; }
            if (g_gemm_f2b && x12_gemm_bf16(W, x + (size_t)m0 * ldx, ldx, Mc, g_gemm_tmp, (bf16*)y + (size_t)m0 * ldy, ldy, s)) continue;
            x12_gemm(W, x + (size_t)m0 * ldx, ldx, Mc, g_gemm_tmp, W.rows, s);
            k_f2b_rows<<<dim3((W.rows + 255) / 256 < 64 ? (W.rows + 255) / 256 : 64, Mc), 256, 0, s>>>(g_gemm_tmp, W.rows, (bf16*)y + (size_t)m0 * ldy, ldy);
        }
    }
}

template <class T> static T* dalloc(size_t n) { void* p; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return (T*)p; }

// T: tokens per step this scratch serves (MAXT for decoding, QE_PREFILL_CHUNK for prompts).
// Prompt chunks only need the last row's logits (logit_rows = MAXT).
constexpr int DMAX = BMAX * MAXT;  // rows of a decode step (all sequences)
static Scratch make_scratch(int T = DMAX, int logit_rows = DMAX, bool prompt = false) {
    Scratch s{};
    s.T = T; s.logit_rows = logit_rows; s.prompt = prompt;
    s.seg = dalloc<int>(4 * BMAX); s.cseg = dalloc<int>(3 * BMAX); CK(cudaMallocHost(&s.h_seg, 4 * BMAX * 4));
    s.slot = dalloc<int>(T); CK(cudaMallocHost(&s.h_slot, T * 4));
    s.mgrp = dalloc<int>(MOE_G + (size_t)T * 8 + 256);  // + expert owners (k_moe_group, prompt chunks)
    s.apart = dalloc<float>((size_t)T * QH() * ATT_MAXP * 258);
    s.xnorm = dalloc<float>(T); s.thr = dalloc<float>(T); s.nsurv = dalloc<int>(T); CK(cudaMallocHost(&s.h_nsurv, T * 4));
    s.uidx = dalloc<int>(VL()); s.umask = dalloc<unsigned>(VL()); s.ucount = dalloc<int>(1); s.bad = dalloc<int>(4);
    s.xa = dalloc<float>((size_t)g_world * HEAD_ROWS * HEAD_AM + 8);
    if (g_lazy_check && !prompt) s.chk = dalloc<float>((size_t)logit_rows * VL());
    s.S = dalloc<bf16>(T * HH); s.xn = dalloc<bf16>(T * HH); s.d = dalloc<bf16>(T * HC_DI); s.inj = nullptr;
    s.low = dalloc<bf16>(T * HC_R); s.g = dalloc<bf16>(T * HH); s.u = dalloc<bf16>(T * H); s.a = dalloc<bf16>(T * H);
    s.qkv = dalloc<bf16>(T * (8192 + 4096 + 64)); s.xc = dalloc<bf16>(T * 8192); s.z = dalloc<bf16>(T * 4096);
    s.ab = dalloc<bf16>(T * 32); s.bb = dalloc<bf16>(T * 32); s.o = dalloc<bf16>(T * 4096); s.y = dalloc<bf16>(T * 4096);
    s.gate = dalloc<bf16>(T * (8192 + 1024 + IDX_ROWS)); s.qbuf = dalloc<bf16>(T * 16 * 256); s.attn = dalloc<bf16>(T * 4096);
    s.zs = dalloc<bf16>(T * 9 * 1024 + 64); s.act = dalloc<bf16>(T * 9 * 512); s.shared = dalloc<bf16>(T * H); s.gam = dalloc<bf16>(T);
    s.routed = dalloc<bf16>(T * H);
    if (g_aux_l[0] >= 0) s.aux = dalloc<bf16>((size_t)2 * T * H);
    s.pk = dalloc<bf16>(T * HH); s.pv = dalloc<bf16>(T * H); s.pgated = dalloc<bf16>(T * HH); s.pcin = dalloc<bf16>(T * HH);
    s.pemb = dalloc<bf16>(T * H); s.pout = dalloc<bf16>(T * HH);
    s.me = dalloc<bf16>(T * H); s.men = dalloc<bf16>(T * H); s.mhn = dalloc<bf16>(T * HH); s.mE = dalloc<bf16>(T * H); s.mhin = dalloc<bf16>(T * HH);
    CK(cudaMallocHost(&s.h_pid, T * 16 * 8)); s.pid = dalloc<int64_t>(T * 16);
    s.pemb_loc = dalloc<bf16>(T * H); s.pemb_all = dalloc<bf16>(T * H);
    s.rlog = dalloc<float>(T * 256); s.wts = dalloc<float>(T * 8); s.ybuf = dalloc<float>(T * 10 * H + 15 * H + 4);  // 8 expert outputs + exchange [2][H]
    s.logits = dalloc<float>((size_t)logit_rows * VOCAB); s.glog = dalloc<float>((size_t)logit_rows * VOCAB); s.af = dalloc<float>(T * H);
    s.amax = dalloc<float>(3 * T); s.gmax = dalloc<float>(3 * T * 8);
    s.ids = dalloc<int>(T); s.eids = dalloc<int>(T * 8); s.pos = dalloc<int>(T);
    CK(cudaMallocHost(&s.h_ids, T * 4)); CK(cudaMallocHost(&s.h_pos, T * 4));
    s.iq = dalloc<bf16>(T * IDX_ROWS); s.iqr = dalloc<bf16>(T * IDX_HQ * IDX_D);
    s.isc = dalloc<float>((size_t)T * (MAXLEN / IDX_R)); s.isel = dalloc<int>(T * IDX_KBLK);
    s.rope = dalloc<bf16>((size_t)MAXLEN * 64);
    k_rope_table<<<MAXLEN, 32>>>(s.rope, MAXLEN);
    return s;
}

static State make_state() {
    State st;
    const size_t NS = NSLOT, ML = (size_t)NSLOT * MAXLEN;
    for (int l = 0; l <= NL; l++) {
        if (l == NL || l % 4 == 3) {
            st.kv[l] = dalloc<bf16>(ML * NKV() * 512);
            st.kraw[l] = dalloc<bf16>(ML * IDX_D); st.kc[l] = dalloc<bf16>(ML / IDX_R * IDX_D);
        } else {
            st.gdn[l] = dalloc<float>(NS * VH() * 128 * 128); st.gconv[l] = dalloc<bf16>(NS * 3 * GCH());
            st.gdn_snap[l] = dalloc<float>(NS * SNAPS * VH() * 128 * 128); st.gconv_snap[l] = dalloc<bf16>(NS * SNAPS * 3 * GCH());
        }
    }
    st.ple_hist = dalloc<bf16>(NS * 9 * HH);
    st.ple_snap = dalloc<bf16>(NS * SNAPS * 9 * HH);
    st.tokens.resize(NSLOT); st.src.assign(NSLOT, -1);
    return st;
}

// New sequence in a slot: zero its recurrent states (graphs keep the buffers, so they are reset in place).
static void reset_slot(State& st, int slot) {
    // Attention and indexer caches need no reset: a position is always written before it is read.
    const size_t ns = (size_t)VH() * 128 * 128, nc = (size_t)3 * GCH();
    for (int l = 0; l < NL; l++) {
        if (st.gdn[l]) CK(cudaMemset(st.gdn[l] + slot * ns, 0, ns * 4));
        if (st.gconv[l]) CK(cudaMemset(st.gconv[l] + slot * nc, 0, nc * 2));
    }
    CK(cudaMemset(st.ple_hist + (size_t)slot * 9 * HH, 0, 9 * HH * 2));
    st.tokens[slot].clear();
    if ((int)st.src.size() > slot) st.src[slot] = -1;
}
static void reset_state(State& st) { reset_slot(st, st.cur); }

// ------------------------------------------------------------------------------------------------
// Forward pieces
// ------------------------------------------------------------------------------------------------
// QE_PROF=1: wall time per part of prompt chunks (synchronises the stream at each mark; diagnosis only)
#include <map>
static int g_prof = 0;  // 1: prompt chunks, 2: also decode steps (graphs off)
static std::map<std::string, double> g_prof_ms;
static std::chrono::steady_clock::time_point g_prof_t;
// QE_PROF=3: prompt phases timed with CUDA events (no synchronisation inside the chunk)
static bool g_pon = false; static std::vector<std::pair<const char*, cudaEvent_t>> g_pev; static std::vector<cudaEvent_t> g_epool;
static void pmark(const char* name, cudaStream_t st) {
    if (g_prof == 3) {
        if (!g_pon) return;
        cudaEvent_t e;
        if (g_epool.empty()) CK(cudaEventCreate(&e)); else { e = g_epool.back(); g_epool.pop_back(); }
        CK(cudaEventRecord(e, st)); g_pev.push_back({name, e});
        return;
    }
    if (!g_prof || (!g_big_gemm && g_prof < 2)) return;
    CK(cudaStreamSynchronize(st));
    auto t = std::chrono::steady_clock::now();
    if (name) g_prof_ms[name] += std::chrono::duration<double, std::milli>(t - g_prof_t).count();
    g_prof_t = t;
}
static void pdump() {
    if (!g_prof) return;
    if (g_prof == 3 && !g_pev.empty()) {
        CK(cudaDeviceSynchronize());
        for (size_t i = 1; i < g_pev.size(); i++) {
            float ms = 0; CK(cudaEventElapsedTime(&ms, g_pev[i - 1].second, g_pev[i].second));
            g_prof_ms[g_pev[i].first ? g_pev[i].first : "(between)"] += ms;
        }
        for (auto& p : g_pev) g_epool.push_back(p.second);
        g_pev.clear();
    }
    double tot = 0; for (auto& kv : g_prof_ms) tot += kv.second;
    for (auto& kv : g_prof_ms) fprintf(stderr, "rank %d prof %-12s %9.1f ms %5.1f %%\n", g_rank, kv.first.c_str(), kv.second, 100 * kv.second / tot);
    g_prof_ms.clear();
}

// HC mix: S -> block input s.u [T][H]; injection logits into s.inj [T][4] (when the module has them).
// normed: s.xn already holds the norm of S (computed by k_hc_combine_norm).
static bool g_hc_w = !getenv("QE_HC_W") || atoi(getenv("QE_HC_W")) != 0;  // k_hc_up_mix_w (same bits, fewer blocks)
// QE_HC_FUSE_ROWS (default 16, 8 = as before): steps of up to this many rows use the fused kernel. Each row's
// arithmetic in k_hc_up_mix_w<M> does not depend on M (its own accumulator, same order), so the bits are the same.
static int g_hc_fuse_rows = getenv("QE_HC_FUSE_ROWS") ? std::max(8, std::min(16, atoi(getenv("QE_HC_FUSE_ROWS")))) : 16;
// QE_HC_FINISH=0: prompt chunks round the HC up projection to bf16 g, then mix (previous path, same bits)
static bool g_hc_finish = !getenv("QE_HC_FINISH") || atoi(getenv("QE_HC_FINISH")) != 0;
static void hc_mix(const HCW& w, Scratch& s, int T, cudaStream_t st, bool normed = false) {
    pmark(nullptr, st);
    KTP("hc_norm");
    if (!normed) pdl_launch(k_hc_norm, dim3(HC, T), 256, 0, st, s.S, w.norm, s.xn, EPS);
    KTP("hc_down");
    gemv(w.down, s.xn, HH, s.d, HC_DI, w.inj ? HC_DI : HC_R, HH, T, st); KTP("hc_up");  // injection logits at s.d[t*HC_DI + 256 + s]
    if (g_fuse_up && T <= (g_hc_w ? g_hc_fuse_rows : 8) && !(T > 8 && g_big_gemm) && w.up.K == HC_R) {
        wrec(w.up.sm, (size_t)HH * HC_R); wrec(w.up.nb, (size_t)HH * HC_R / 2);
        if (g_hc_w) switch (T) {
#define CASE(k) case k: pdl_launch((k_hc_up_mix_w<k>), H / 8, 256, 0, st, w.up, s.d, HC_DI, s.xn, s.u); break;
            CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
            CASE(9) CASE(10) CASE(11) CASE(12) CASE(13) CASE(14) CASE(15) CASE(16)  // shared steps (QE_HC_FUSE_ROWS)
#undef CASE
        } else switch (T) {
#define CASE(k) case k: pdl_launch((k_hc_up_mix<k>), H / 2, 256, 0, st, w.up, s.d, HC_DI, s.xn, s.u); break;
            CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
#undef CASE
        }
    } else {
        pdl_launch(k_hc_silu, T, HC_R, 0, st, s.d, HC_DI, s.low);
        // prompt chunks: x12_gemm would take launch_dense<128,64,64,32> with one slice here (128 row tiles);
        // the same panels, then escapes + bf16 rounding + gate mix in one kernel (same bits)
        if (g_hc_finish && g_big_gemm && T > 64 && T <= 1024 && w.up.K == HC_R && w.up.rows == HH) {
            wrec(w.up.sm, (size_t)HH * HC_R); wrec(w.up.nb, (size_t)HH * HC_R / 2);
            const size_t need = (size_t)T * HH;
            if (need > g_gemm_tmp_n) { if (g_gemm_tmp) CK(cudaFree(g_gemm_tmp)); CK(cudaMalloc(&g_gemm_tmp, need * 4)); g_gemm_tmp_n = need; }
            x12::panel_gemm<128, 64, 64, 32><<<dim3((HH - 1) / 64 + 1, (T - 1) / 128 + 1, 1), 128, 0, st>>>(w.up, s.low, HC_R, T, g_gemm_tmp, HH);
            CK(cudaGetLastError());
            k_hc_finish_gate<<<dim3(H / 256, T), 256, 0, st>>>(w.up, g_gemm_tmp, s.low, s.xn, s.u);
            CK(cudaGetLastError());
        } else {
            gemv(w.up, s.low, HC_R, s.g, HH, HH, HC_R, T, st);
            pdl_launch(k_hc_gate_mix, dim3(H / 256, T), 256, 0, st, s.g, s.xn, s.u);
        }
    }
    pmark("hc_mix", st);
}

// QE_GDN_PREP=0: prompt chunks use the decode GDN kernels (k_gdn_conv, k_gdn_recurrent) as before
static bool g_gdn_prep = !getenv("QE_GDN_PREP") || atoi(getenv("QE_GDN_PREP")) != 0;
static float* g_gdn_qk = nullptr; static size_t g_gdn_qk_n = 0;  // prompt: prepared q, k [T][2][KH][128] then alpha, beta [T][VH][2]
static void gdn_layer(const LayerW& w, State& state, int l, Scratch& s, int T, cudaStream_t st) {
    const int C = GCH(), NV = VH() * 128, LD = C + NV + 2 * VH();  // per token: qkv | z | a | b
    pmark(nullptr, st);
    KTP("gdn_in");
    gemv(w.gin, s.u, H, s.qkv, LD, LD, H, T, st);
    pmark("gdn_in", st); KTP("gdn_rec");
    const bf16 *zp = s.qkv + C, *ap = zp + NV, *bp = ap + VH();
    const bool snap = !s.prompt;  // prompt chunks are never rolled back
    if (!snap && g_gdn_prep) {  // prompt chunk: same arithmetic, conv tiles in parallel, per-row inputs prepared once
        const size_t nqk = (size_t)T * 2 * KH() * 128, need = nqk + (size_t)T * VH() * 2;
        if (need > g_gdn_qk_n) { if (g_gdn_qk) CK(cudaFree(g_gdn_qk)); CK(cudaMalloc(&g_gdn_qk, need * 4)); g_gdn_qk_n = need; }
        float *qk = g_gdn_qk, *abf = g_gdn_qk + nqk;
        pdl_launch(k_gdn_conv_tiled, dim3((C + 255) / 256, (T + GDN_CT - 1) / GDN_CT, trim_active ? 1 : BMAX), 256, 0, st, s.qkv, state.gconv[l], w.conv, s.xc, C, LD, s.seg);
        pdl_launch(k_gdn_prep, dim3(T, KH()), 32, 0, st, s.xc, ap, bp, w.A_log, w.dt_bias, qk, abf, LD);
        pdl_launch(k_gdn_recurrent_prep, dim3(VH(), 4, trim_active ? 1 : BMAX), 32, 0, st, s.xc, qk, abf, state.gdn[l], s.o, KH(), s.seg);
    } else {
    pdl_launch(k_gdn_conv, dim3((C + 255) / 256, trim_active ? 1 : BMAX), 256, 0, st, s.qkv, state.gconv[l], w.conv, s.xc, C, snap ? state.gconv_snap[l] : nullptr, LD, s.seg);
    pdl_launch(k_gdn_recurrent, dim3(VH(), 4, trim_active ? 1 : BMAX), 32, 0, st, s.xc, ap, bp, w.A_log, w.dt_bias, state.gdn[l], s.o, KH(), snap ? state.gdn_snap[l] : nullptr, LD, s.seg);
    }
    pdl_launch(k_gdn_norm_gate, dim3(VH(), T), 128, 0, st, s.o, zp, w.gnorm, s.y, EPS, LD);
    pmark("gdn_rec", st);
    KTP("gdn_out");
    gemv(w.out, s.y, NV, s.af, H, H, NV, T, st);  // partial sum over this GPU's heads
    pmark("gdn_out", st);
    allreduce(s.af, (size_t)T * H, st);
    pmark("allreduce", st);
    // rounded to bf16 inside k_hc_combine_f
}

static void qsa_layer(const LayerW& w, State& state, int l, Scratch& s, int T, cudaStream_t st) {
    const int NQ = QH() * 512, NKVD = NKV() * 256, LD = NQ + 2 * NKVD + IDX_ROWS;  // per token: [q0 g0 q1 g1 ...] | v | k | indexer
    pmark(nullptr, st);
    KTP("qsa_in");
    gemv(w.qvk, s.u, H, s.gate, LD, LD, H, T, st);
    pmark("qsa_in", st); KTP("qsa_index");
    // q: norm + rope -> qbuf [T][QH][256]
    pdl_launch((k_norm_rope<256>), dim3(QH(), T), 128, 0, st, s.gate, LD, 512, s.qbuf, QH() * 256, 256, w.qn, s.rope, s.pos, EPS, false, (const int*)nullptr, 0);
    // k: norm + rope -> cache K slots at the tokens' positions; v -> cache V slots
    pdl_launch((k_norm_rope<256>), dim3(NKV(), T), 128, 0, st, s.gate + NQ + NKVD, LD, 256, state.kv[l], NKV() * 512, 512, w.kn, s.rope, s.pos, EPS, true, s.slot, MAXLEN);
    pdl_launch(k_store_v, T, 256, 0, st, s.gate + NQ, LD, state.kv[l], s.pos, NKV(), s.slot, MAXLEN);
    // indexer (spec qsa section 4): caches every step, block selection past the dense limit
    const bf16* iq = s.gate + NQ + 2 * NKVD;
    pdl_launch((k_norm_rope<IDX_D>), dim3(IDX_HQ, T), 128, 0, st, iq, LD, IDX_D, s.iqr, IDX_HQ * IDX_D, IDX_D, w.iqn, s.rope, s.pos, EPS, false, (const int*)nullptr, 0);
    pdl_launch(k_idx_store, T, IDX_D, 0, st, iq, LD, state.kraw[l], s.pos, s.slot, MAXLEN);
    pdl_launch(k_idx_compress, T, IDX_D, 0, st, state.kraw[l], state.kc[l], s.pos, w.ikn, s.rope, EPS, s.slot, MAXLEN);
    const int maxV = MAXLEN / IDX_R;
    pdl_launch(k_idx_score, dim3(IDX_SCORE_BLOCKS, T), 256, 0, st, s.iqr, state.kc[l], s.pos, s.isc, maxV, s.slot);
    pdl_launch(k_idx_topk, T, 1024, 0, st, s.isc, s.pos, s.isel, maxV);
    pmark("qsa_index", st); KTP("qsa_attn");
    if (g_split_attn) {
        pdl_launch(k_attn_split, dim3(NKV(), T, ATT_MAXP), 256, 0, st, s.qbuf, state.kv[l], s.pos, s.isel, s.slot, MAXLEN, QH(), s.apart, g_att_exact);
        pdl_launch(k_attn_combine, dim3(QH(), T), 256, 0, st, s.apart, s.gate + 256, LD, s.pos, s.attn);
    } else
        pdl_launch(k_attn_decode, dim3(QH(), T), 256, 0, st, s.qbuf, s.gate + 256, LD, state.kv[l], s.pos, s.attn, s.isel, s.slot, MAXLEN);
    pmark("qsa_attn", st); KTP("qsa_out");
    gemv(w.o, s.attn, QH() * 256, s.af, H, H, QH() * 256, T, st);  // partial sum over this GPU's heads
    pmark("qsa_out", st);
    allreduce(s.af, (size_t)T * H, st);
    pmark("allreduce", st);
    // rounded to bf16 inside k_hc_combine_f
}

#include "whole.cuh"
#include "fuse1.cuh"

// TP2 whole experts only. Share one launch between the independent activation
// and packing grids. The following shared down projection writes ex[0:T*H],
// leaving the packed suffix and its four padding words intact.
__global__ void k_shared_pack8(const bf16* z, bf16* act, const float* y,
                               bf16* out, const int* groups, int T) {
    pdl_enter();
    static_assert(H == 2048);
    int row = blockIdx.x;
    int j = threadIdx.x;
    if (row < T) {
        const bf16* x = z + row * 513 + j;
        act[row * 256 + j] = f2b(siluf_(b2f(x[0])) * b2f(x[256]));
    } else {
        int i = (row - T) * 256 + j;
        out[i] = groups[620 + i/H] >= 0 ? f2b(y[i]) : f2b(0.f);
        if (i < 8) out[T*8*H + i] = f2b(0.f);
    }
}
static const bool g_moe_whole = !getenv("QE_MOE_WHOLE") || atoi(getenv("QE_MOE_WHOLE")) == 1;  // default on (needs the RDMA exchange)
static void moe(const LayerW& w, Scratch& s, int T, cudaStream_t st, int layer=-1) {
    pmark(nullptr, st);
    KTP("moe_router");
    gemv(w.router, s.u, H, s.rlog, 256, 256, H, T, st); KTP("moe_topk");
    // Steps of many rows (QE_PARITY_ROWS): plain parity placement, each GPU computes the experts of its
    // parity, so each expert is read by one GPU only (per-token 4/4 balancing reads moved experts twice).
    // Prompt chunks (no batch to stay invariant to) use it from QE_PROMPT_PARITY_ROWS rows.
    const bool par = g_world == 2 && !(s.prompt && T > g_gemv_rows) && T >= (s.prompt ? g_prompt_parity_rows : g_parity_rows);
    const bool whole = g_moe_whole && g_rx && !s.prompt && !par && g_balance && g_world==2 && T>=2 && T<=5;
    const bool fmoe = whole && g_fuse_moe;  // QE_FUSE_MOE (fuse1.cuh): top-k + placement, up projection + activation
    const bool fsh = fmoe && g_fuse_moe >= 2;  // QE_FUSE_MOE=2: + the shared expert's up projection
    const bool fsd = fsh && g_fuse_moe >= 3 && IL() == 256;  // QE_FUSE_MOE=3: + its activation and down projection
    if (fmoe) {
        pdl_launch(k_topk_place8, 1, 256, 0, st, s.rlog, s.eids, s.wts, g_rank^(layer>0 ? layer%2:0), s.mgrp, T);
        if (g_fuse_check) {
            pdl_launch(k_router_topk, T, 32, 0, st, s.rlog, g_fc.ids, g_fc.wts, 0);
            k_place8<<<1,256,0,st>>>(g_fc.ids,g_rank^(layer>0 ? layer%2:0),g_fc.g,T);
            pdl_launch(k_fc_cmp_moe, 1, 256, 0, st, (const int*)s.mgrp, (const int*)g_fc.g, (const int*)s.eids, (const int*)g_fc.ids, (const float*)s.wts, (const float*)g_fc.wts, (const bf16*)nullptr, (const bf16*)nullptr, T, g_fc.bad, 0);
        }
    } else
    pdl_launch(k_router_topk, T, 32, 0, st, s.rlog, s.eids, s.wts, par ? 1 : 0);
    // Identical configuration required on both ranks (checked by the start-up handshake; g_rx is agreed
    // by rx_init, so a failed RDMA set-up turns this off on both). Limit the packed payload to five rows.
    static_assert(5*5*H+4 <= RX_SLOT_FLOATS);
    if (whole && g_moe_stats) pdl_launch(k_moe_count, 1, 256, 0, st, (const int*)s.eids, T);
    KTP("moe_place"); if (whole && !fmoe) KTL();
    if (fmoe) {}
    else if (whole) k_place8<<<1,256,0,st>>>(s.eids,g_rank^(layer>0 ? layer%2:0),s.mgrp,T);
    else if (!par && g_balance && g_world == 2 && T >= 2 && T <= 8) pdl_launch(k_balance_groups, 1, 128, 0, st, s.eids, s.wts, T);
    else if (!par && g_balance && g_world == 2 && !s.prompt && T > 8 && T <= g_balance_rows) pdl_launch(k_balance_groups16, 1, 256, 0, st, s.eids, s.wts, T);
    const int KLn = par ? 8 : KL(), koff = par ? 0 : g_rank * KLn, I = IL();
    const int pp = !par ? -1 : (s.prompt && g_prompt_own ? 2 + g_rank : g_rank);  // prompt: experts given to GPUs by load
    KTP("moe_up"); if (whole) KTL();
    bf16* zsh = s.zs + (size_t)T * 8 * 1024;  // per token: gate(I) | up(I) | shared-expert gate logit
    const int LDS = 2 * I + 1;
    if (fmoe) {
        const int nsb = fsh ? (LDS * 32 + 255) / 256 : 0;  // the blocks k_pgemv would launch for the shared rows
        if (fsh) { wrec(w.sgu.sm, (size_t)LDS * H); wrec(w.sgu.nb, (size_t)LDS * H / 2); }
        switch (T) {
#define CASE(k) case k: k_gemv8_upact<k><<<nsb+512*T,256,0,st>>>(w.gu,s.u,s.mgrp,s.act,w.sgu,zsh,LDS,nsb); break;
            CASE(2) CASE(3) CASE(4) CASE(5)
#undef CASE
        }
        if (g_fuse_check) {
            k_gemv8<true,true><<<512*T,256,0,st>>>(w.gu,s.u,s.mgrp,g_fc.z);
            k_act8<<<T*8,256,0,st>>>(g_fc.z,g_fc.act,s.mgrp);
            pdl_launch(k_fc_cmp_moe, 1, 256, 0, st, (const int*)s.mgrp, (const int*)s.mgrp, (const int*)nullptr, (const int*)nullptr, (const float*)nullptr, (const float*)nullptr, (const bf16*)s.act, (const bf16*)g_fc.act, T, g_fc.bad, 1);
            if (fsh) {
                gemv(w.sgu, s.u, H, g_fc.zsh, LDS, LDS, H, T, st);
                pdl_launch(k_fc_cmp_moe, 1, 256, 0, st, (const int*)nullptr, (const int*)nullptr, (const int*)nullptr, (const int*)nullptr, (const float*)nullptr, (const float*)nullptr, (const bf16*)zsh, (const bf16*)g_fc.zsh, T, g_fc.bad, 2);
            }
        }
    }
    else if (whole) k_gemv8<true,true><<<512*T,256,0,st>>>(w.gu,s.u,s.mgrp,s.zs);
    else if (s.prompt && T > g_gemv_rows) x12_moe_up(w.gu, s.u, s.eids, s.zs, T, 1024, KLn, koff, st);  // prompt chunk: grouped GEMM per expert
    else if (T > 1) {  // several tokens: each expert's weights read once (bit-identical to the per-pair kernel)
        // plain launches: with PDL on these two, greedy batched output departed from solo (bisected 11/12/2026)
        KTL(); KTL();
        k_moe_group<<<1, 256, 0, st>>>(s.eids, T, KLn, koff, s.mgrp, pp, s.mgrp + MOE_G + (size_t)T * 8);
        k_moe_up_g<<<(std::min(256, T * KLn) * 1024 * 32 + 255) / 256, 256, 0, st>>>(w.gu, s.u, s.mgrp, s.zs, 1024, KLn);
    }
    else pdl_launch(k_moe_up, (T * KLn * 1024 * 32 + 255) / 256, 256, 0, st, w.gu, s.u, s.eids, s.zs, T, 1024, KLn, koff);
    pmark("moe_up", st);
    KTP("moe_act"); if (whole && !fmoe) KTL();
    if (fmoe) {}
    else if(whole) k_act8<<<T*8,256,0,st>>>(s.zs,s.act,s.mgrp);
    else pdl_launch(k_silu_mul, T * KLn, 256, 0, st, s.zs, s.act, 512, 0);
    KTP("moe_down"); if (whole) KTL();
    if (fsd) {
        const int nsd = (H * 32 + 255) / 256;  // the blocks k_pgemv would launch for the shared down rows
        wrec(w.sdown.sm, (size_t)H * 256); wrec(w.sdown.nb, (size_t)H * 256 / 2);
        float* exs = s.ybuf + (size_t)T * 8 * H;
        switch (T) {
#define CASE(k) case k: k_gemv8_downsh<k><<<nsd+1024*T,256,0,st>>>(w.down,s.act,s.mgrp,s.ybuf,w.sdown,zsh,exs,nsd); break;
            CASE(2) CASE(3) CASE(4) CASE(5)
#undef CASE
        }
        if (g_fuse_check) {
            k_gemv8<false,true><<<1024*T,256,0,st>>>(w.down,s.act,s.mgrp,g_fc.y);
            pdl_launch(k_fc_cmp_f, 1, 256, 0, st, (const float*)s.ybuf, (const float*)g_fc.y, (const int*)s.mgrp, T, 0, g_fc.bad);
            pdl_launch(k_silu_mul, T, 256, 0, st, (const bf16*)zsh, g_fc.ash, 256, LDS);
            gemv(w.sdown, g_fc.ash, 256, g_fc.exs, H, H, 256, T, st);
            pdl_launch(k_fc_cmp_f, 1, 256, 0, st, (const float*)exs, (const float*)g_fc.exs, (const int*)nullptr, T, T * H, g_fc.bad);
        }
    }
    else if (whole) k_gemv8<false,true><<<1024*T,256,0,st>>>(w.down,s.act,s.mgrp,s.ybuf);
    else if (s.prompt && T > g_gemv_rows) x12_moe_down(w.down, s.act, s.eids, s.ybuf, T, 512, KLn, koff, st);
    else if (T > 1) pdl_launch(k_moe_down_g, (std::min(256, T * KLn) * H * 32 + 255) / 256, 256, 0, st, w.down, s.act, s.mgrp, s.ybuf, 512);
    else pdl_launch(k_moe_down, (T * KLn * H * 32 + 255) / 256, 256, 0, st, w.down, s.act, s.eids, s.ybuf, T, 512, KLn, koff);
    // exchange buffer [t][2][H]: partial routed sum, partial shared expert
    float* ex = s.ybuf + (size_t)T * 8 * H;
    pmark("moe_down", st);
    const bool fused = whole && trim_active && I==256 && !fsd;
    KTP("moe_pack"); if (whole && !fused) KTL();  // with the fused pack, k_shared_pack8 (pdl_launch) carries its own label
    if(whole && !fused) k_pack8<<<64*T,256,0,st>>>(s.ybuf,(bf16*)(ex+T*H),s.mgrp,T);
    else if(!whole) pdl_launch(k_moe_partial, T, 256, 0, st, s.ybuf, s.wts, ex, KLn, koff, 2 * H, s.eids, pp, s.mgrp + MOE_G + (size_t)T * 8);
    // shared expert (split along its intermediate dimension): z = [gate(I) | up(I)] per token
    bf16* ash = s.act + (size_t)T * 8 * 512;
    KTP("moe_sh_up");
    if (!fsh) gemv(w.sgu, s.u, H, zsh, LDS, LDS, H, T, st); KTP("moe_sh_act");
    if (fsd) {}
    else if(fused) pdl_launch(k_shared_pack8,65*T,256,0,st,zsh,ash,s.ybuf,(bf16*)(ex+T*H),s.mgrp,T);
    else pdl_launch(k_silu_mul, T, 256, 0, st, zsh, ash, I, LDS); KTP("moe_sh_down");
    if (!fsd) gemv(w.sdown, ash, I, whole?ex:ex+H, whole?H:2*H, H, I, T, st);
    pmark("moe_shared", st);
    if(whole) {
        allreduce(ex,(size_t)T*5*H+4,st,RX_FMT_MOE8);
        KTP("moe_unpack"); KTL();
        k_unpack8<<<8*T,256,0,st>>>(ex,s.wts,s.ybuf,T);
        ex=s.ybuf;
    } else allreduce(ex, (size_t)T * 2 * H, st);
    pmark("allreduce", st);
    s.ex = ex;  // routed and shared sums, rounded inside k_hc_combine_f
    s.gam_p = zsh + 2 * I; s.ld_gam = LDS;
}

// PLE n-gram ids and embedding gather on the host (the 41 GB table stays memory-mapped).
static double g_ple_ms = 0; static long g_ple_calls = 0;
// n-gram row ids of n new tokens following hist, written to pid[n][NHL]
static void ple_rows(const PLEW& e, const std::vector<int>& hist, const int* chunk, int n, int64_t* pid) {
    auto t0 = std::chrono::steady_clock::now();
    int p0 = (int)hist.size();
    auto tok = [&](int p) -> int64_t { return p >= p0 ? chunk[p - p0] : (p >= 0 ? hist[p] : EOS); };
    for (int j = 0; j < n; j++) {
        int p = p0 + j;
        int64_t c0 = tok(p), c1 = tok(p - 1), c2 = tok(p - 2);
        if (c1 == EOS) c2 = EOS;
        for (int hl = 0; hl < e.NHL; hl++) {
            int h = e.h0 + hl;
            uint64_t mixed = (uint64_t)c0 * (uint64_t)e.mult[0];
            mixed ^= (uint64_t)c1 * (uint64_t)e.mult[1];
            if (h >= 8) mixed ^= (uint64_t)c2 * (uint64_t)e.mult[2];
            int64_t r = (int64_t)mixed % e.sizes[h];
            if (r < 0) r += e.sizes[h];
            pid[j * e.NHL + hl] = e.hbase[h] + r;  // local row of the device table
        }
    }
    g_ple_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); g_ple_calls++;
}
// gather the T rows staged in s.h_pid
static void ple_gather(const PLEW& e, int T, Scratch& s, cudaStream_t st) {
    CK(cudaMemcpyAsync(s.pid, s.h_pid, (size_t)T * e.NHL * 8, cudaMemcpyHostToDevice, st));
    // local heads -> [T][NHL*128]; gathered over GPUs -> [W][T][NHL*128]; reordered into pemb [T][2048]
    pdl_launch(k_ple_gather, dim3(e.NHL, T), 128, 0, st, e.dtab, s.pid, g_world > 1 ? s.pemb_loc : s.pemb, e.NHL);
    if (g_world > 1) {
        NC(ncclAllGather(s.pemb_loc, s.pemb_all, (size_t)T * e.NHL * 128, ncclBfloat16, g_comm, st));
        pdl_launch(k_ple_place, T, 256, 0, st, s.pemb_all, s.pemb, T, e.NHL * 128);
    }
}

static void ple_layer(const Model& m, State& state, int T, Scratch& s, cudaStream_t st) {
    const PLEW& e = m.ple;
    gemv(e.key, s.pemb, H, s.pk, HH, HH, H, T, st);
    gemv(e.val, s.pemb, H, s.pv, H, H, H, T, st);
    pdl_launch(k_ple_gate, dim3(HC, T), 256, 0, st, s.pk, s.pv, s.S, e.nk, e.nq, e.nc, s.pgated, s.pcin, EPS);
    pdl_launch(k_ple_conv, dim3(HH / 256, trim_active ? 1 : BMAX), 256, 0, st, s.pcin, s.pgated, s.S, e.conv, state.ple_hist, s.pout, s.prompt ? nullptr : state.ple_snap, s.seg);
    CK(cudaMemcpyAsync(s.S, s.pout, (size_t)T * HH * 2, cudaMemcpyDeviceToDevice, st));
}

// Host preparation of a step: token ids, positions, slots, segments and (target steps) the PLE n-gram rows
// (the 41 GB table stays memory-mapped on the host), copied asynchronously before the GPU part. Returns T.
static void materialize_slot(State& state, int slot, cudaStream_t st);
static int prepare(const Model& m, State& state, Scratch& s, const std::vector<SegIn>& segs, bool ple, cudaStream_t st) {
    // The host staging buffers are read by asynchronous copies of the previous step: wait for them before
    // overwriting (a rank that never reads results runs ahead).
    CK(cudaStreamSynchronize(st));
    if ((int)segs.size() > BMAX) { fprintf(stderr, "more than %d sequences in a step\n", BMAX); exit(1); }
    int r = 0;
    for (int b = 0; b < BMAX; b++) {
        s.h_seg[3 * b] = r; s.h_seg[3 * b + 1] = 0; s.h_seg[3 * b + 2] = 0; s.h_seg[3 * BMAX + b] = -1;
        if (b >= (int)segs.size()) continue;
        const SegIn& g = segs[b];
        if (ple) {  // target step: recurrent states read from their current place, written to the main buffers
            if (s.prompt) materialize_slot(state, g.slot, st);  // prompt kernels read the main buffers only
            s.h_seg[3 * BMAX + b] = state.src[g.slot];
            state.src[g.slot] = -1;
        }
        const int p0 = g.pos0 >= 0 ? g.pos0 : (int)state.tokens[g.slot].size();
        if (p0 + g.n > MAXLEN) { fprintf(stderr, "context longer than %d tokens (QE_MAX_CONTEXT)\n", MAXLEN); exit(1); }
        if (r + g.n > s.T) { fprintf(stderr, "step of more than %d rows\n", s.T); exit(1); }
        for (int t = 0; t < g.n; t++) { s.h_ids[r + t] = g.toks[t]; s.h_pos[r + t] = p0 + t; s.h_slot[r + t] = g.slot; }
        s.h_seg[3 * b + 1] = g.n; s.h_seg[3 * b + 2] = g.slot;
        if (ple) ple_rows(m.ple, state.tokens[g.slot], g.toks, g.n, s.h_pid + (size_t)r * m.ple.NHL);
        r += g.n;
    }
    CK(cudaMemcpyAsync(s.ids, s.h_ids, r * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(s.pos, s.h_pos, r * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(s.slot, s.h_slot, r * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(s.seg, s.h_seg, 4 * BMAX * 4, cudaMemcpyHostToDevice, st));
    if (ple) ple_gather(m.ple, r, s, st);
    return r;
}

// GPU part of a step for T tokens; position-independent launch sequence, so it can be captured once
// per T as a CUDA graph. Leaves fp32 logits in s.logits [T][VOCAB].
static void run_layers(const Model& m, State& state, Scratch& s, int T, cudaStream_t st) {
    KTLAYER(-1); KTP("embed");
    pdl_launch(k_embed, T, 256, 0, st, m.embed, s.ids, s.S);
    bool normed = false;  // s.xn holds the next mixer's norm (fused into the previous combine)
    for (int l = 0; l < NL; l++) {
        const LayerW& w = m.L[l];
        KTLAYER(l);
        if (l == 1) { pmark(nullptr, st); KTP("ple"); ple_layer(m, state, T, s, st); pmark("ple", st); normed = false; }  // PLE changes S
        hc_mix(w.ahc, s, T, st, normed);
        if (s.aux && (l == g_aux_l[0] || l == g_aux_l[1]))
            CK(cudaMemcpyAsync(s.aux + (size_t)(l == g_aux_l[0] ? 0 : 1) * s.T * H, s.u, (size_t)T * H * 2, cudaMemcpyDeviceToDevice, st));
        if (w.full) qsa_layer(w, state, l, s, T, st);
        else gdn_layer(w, state, l, s, T, st);
        KTP("combine_a");
        if (g_fuse_norm) pdl_launch(k_hc_combine_norm, dim3(HC, T), 256, 0, st, s.S, s.af, H, (const float*)nullptr, (const bf16*)nullptr, s.d + HC_R, HC_DI, 1, (const bf16*)w.mhc.norm, s.xn, EPS);
        else pdl_launch(k_hc_combine_f, T, 256, 0, st, s.S, s.af, H, (const float*)nullptr, (const bf16*)nullptr, s.d + HC_R, HC_DI, 1);
        hc_mix(w.mhc, s, T, st, g_fuse_norm);
        moe(w, s, T, st, l);
        const HCW& nx = l + 1 < NL ? m.L[l + 1].ahc : m.final_hc;
        KTP("combine_m");
        if (g_fuse_norm) pdl_launch(k_hc_combine_norm, dim3(HC, T), 256, 0, st, s.S, s.ex, 2 * H, s.ex + H, s.gam_p, s.d + HC_R, HC_DI, s.ld_gam, (const bf16*)nx.norm, s.xn, EPS);
        else pdl_launch(k_hc_combine_f, T, 256, 0, st, s.S, s.ex, 2 * H, s.ex + H, s.gam_p, s.d + HC_R, HC_DI, s.ld_gam);
        normed = g_fuse_norm;
    }
    KTLAYER(NL);
    hc_mix(m.final_hc, s, T, st, normed);
    pmark(nullptr, st); KTP("lm_head");
    if (T <= s.logit_rows && lazy_rows(T) && !s.prompt)  // logits: refine(), once the selection rule of each row is known
        pdl_launch(k_rownorm, T, 256, 0, st, s.u, s.xnorm);
    else if (T <= s.logit_rows) gemv(m.lm_head, s.u, H, s.logits, VL(), VL(), H, T, st);  // local vocabulary rows: [T][VL]
    else gemv(m.lm_head, s.u + (size_t)(T - 1) * H, H, s.logits, VL(), VL(), H, 1, st);  // prompt chunk: last row only, as row 0
    pmark("lm_head", st);
}

static bool g_use_graphs = true;
static std::vector<Segment> g_graph[4][DMAX + 1];  // [lazy head in use][rows]
#ifdef QE_KT
static std::vector<KtLab> g_kt_labv[DMAX + 1]; static double g_kt_prep = 0, g_kt_replay = 0; static bool g_kt_rec = false;
#endif

// Target step over several sequences (one segment each); logits rows follow the segments' rows.
static void head_stats_collect();
static int forward(const Model& m, State& state, Scratch& s, const std::vector<SegIn>& segs, cudaStream_t st) {
    auto t0 = std::chrono::steady_clock::now();
    head_stats_collect();
    const int T = prepare(m, state, s, segs, true, st);
#ifdef QE_KT
    auto kt1 = std::chrono::steady_clock::now(); g_kt_prep += std::chrono::duration<double, std::milli>(kt1 - t0).count();
#endif
    if (g_prof && s.prompt) {
        CK(cudaStreamSynchronize(st));
        g_prof_ms["prepare"] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    if (!g_use_graphs || s.prompt) {  // prompt scratch: eager (graphs hold the decode scratch's pointers)
        g_big_gemm = s.prompt && T > g_gemm_rows;
        run_layers(m, state, s, T, st);
        g_big_gemm = false;
    }
    else {
        trim_active = trim_plan && segs.size()==1 && !s.prompt;
        std::vector<Segment>& gr = g_graph[(trim_active?2:0)+(lazy_rows(T)?1:0)][T];
        if (gr.empty()) {
            const bool one = g_inline_rx && g_rx && !g_no_comm && g_world==2 &&
                             !g_segtime && !g_pf_bytes && T>=2 && T<=5;
#ifdef QE_KT
            if (g_kt_rec) { g_kt_labv[T].clear(); g_kt_lab = &g_kt_labv[T]; }
#endif
            capture_segments(gr, st, [&] { run_layers(m,state,s,T,st); }, one);
#ifdef QE_KT
            g_kt_lab = nullptr;
#endif
        }
        trim_active=false;
        replay(gr, st);
        fuse_check_step(st);
#ifdef QE_KT
        g_kt_replay += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - kt1).count();
#endif
    }
    for (const SegIn& g : segs) state.tokens[g.slot].insert(state.tokens[g.slot].end(), g.toks, g.toks + g.n);
    s.lazy = lazy_rows(T) && !s.prompt && T <= s.logit_rows; s.refined.assign(T, 0);
    return T;
}
static void forward(const Model& m, State& state, Scratch& s, const int* chunk, int T, cudaStream_t st) {
    forward(m, state, s, std::vector<SegIn>{{state.cur, chunk, T}}, st);
}

// Keep only the first a+1 tokens of the last step (T tokens): restore the recurrent states saved after
// token a and forget the rest. Attention caches need nothing: later steps overwrite those positions
// before reading them.
// Recurrent states after a rollback stay in snapshot a: the next target step of the slot reads them from
// there (seg source index) and writes its results to the main buffers, so no copy is made.
static void materialize_slot(State& state, int slot, cudaStream_t st) {
    const int a = state.src[slot];
    if (a < 0) return;
    const size_t ns = (size_t)VH() * 128 * 128, nc = (size_t)3 * GCH(), np = (size_t)9 * HH;
    for (int l = 0; l < NL; l++) {
        if (!state.gdn[l]) continue;
        CK(cudaMemcpyAsync(state.gdn[l] + slot * ns, state.gdn_snap[l] + (slot * SNAPS + a) * ns, ns * 4, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(state.gconv[l] + slot * nc, state.gconv_snap[l] + (slot * SNAPS + a) * nc, nc * 2, cudaMemcpyDeviceToDevice, st));
    }
    CK(cudaMemcpyAsync(state.ple_hist + slot * np, state.ple_snap + (slot * SNAPS + a) * np, np * 2, cudaMemcpyDeviceToDevice, st));
    state.src[slot] = -1;
}
static void commit_slot(State& state, int slot, int a, int T, cudaStream_t st) {
    if (a >= T - 1) return;
    state.src[slot] = a;
    state.tokens[slot].resize(state.tokens[slot].size() - (T - 1 - a));
}
static void commit(State& state, int a, int T, cudaStream_t st) { commit_slot(state, state.cur, a, T, st); }

// MTP head over T rows: hidden input s.mhin [T][4H] (the target's pre-final-mixer state), token ids
// (the token that follows each target position) and positions. Leaves the draft logits in s.logits
// and the MTP's own pre-mixer state in s.S (the hidden input of the next draft step).
// Row b of S <- last row of segment b (dst: B*HH scratch); cseg: segment b = row b, one row.
__global__ void k_last_rows(const bf16* __restrict__ S, const int* __restrict__ seg, bf16* __restrict__ dst, int* __restrict__ cseg, int HHn) { pdl_enter();
    const int b = blockIdx.x, n = seg[3 * b + 1];
    if (threadIdx.x == 0) { cseg[3 * b] = b; cseg[3 * b + 1] = n > 0 ? 1 : 0; cseg[3 * b + 2] = seg[3 * b + 2]; }
    if (n <= 0) return;
    const uint4* src = (const uint4*)(S + (size_t)(seg[3 * b] + n - 1) * HHn);
    uint4* d = (uint4*)(dst + (size_t)b * HHn);
    for (int i = threadIdx.x; i < HHn / 8; i += blockDim.x) d[i] = src[i];
}
static void mtp_layers(const Model& m, State& state, Scratch& s, int T, cudaStream_t st) {
    const MTPW& w = m.mtp;
    pdl_launch(k_embed_row, T, 256, 0, st, m.embed, s.ids, s.me);
    pdl_launch(k_gemma_norm, T, 256, 0, st, s.me, w.ne, s.men, H, EPS);
    pdl_launch(k_gemma_norm, T, 1024, 0, st, s.mhin, w.nh, s.mhn, HH, EPS);  // one RMS over the four streams
    gemv(w.fc_e, s.men, H, s.mE, H, H, H, T, st);
    gemv(w.fc_h, s.mhn, H, s.S, H, H, H, 4 * T, st);                  // F[t][s] for each stream
    pdl_launch(k_add_streams, T, 256, 0, st, s.S, s.mE);                      // S0 = bf16(F + E)
    const LayerW& L = w.L;
    hc_mix(L.ahc, s, T, st);
    qsa_layer(L, state, NL, s, T, st);
    pdl_launch(k_hc_combine_f, T, 256, 0, st, s.S, s.af, H, (const float*)nullptr, (const bf16*)nullptr, s.d + HC_R, HC_DI, 1);
    // Only each segment's last row goes on (the other rows only fill the MTP's attention cache, written
    // above): those rows are compacted to rows 0..B-1 for the MoE, the mixers and the draft logits.
    const int B = s.nseg;
    const int* hseg = s.seg;
    if (B < T) {
        pdl_launch(k_last_rows, BMAX, 256, 0, st, s.S, s.seg, s.mhin, s.cseg, HH);
        CK(cudaMemcpyAsync(s.S, s.mhin, (size_t)B * HH * 2, cudaMemcpyDeviceToDevice, st));
        T = B; hseg = s.cseg;
    }
    hc_mix(L.mhc, s, T, st);
    moe(L, s, T, st);
    pdl_launch(k_hc_combine_f, T, 256, 0, st, s.S, s.ex, 2 * H, s.ex + H, s.gam_p, s.d + HC_R, HC_DI, s.ld_gam);
    hc_mix(w.final_hc, s, T, st);
    // draft logits of each segment's last row (rows 0..B-1 of s.u), as rows 0..B-1: one pass over the
    // 4-bit head for all of them (same per-row arithmetic as k_gemv_q4); MTP state of segment b in s.S row b
    (void)hseg;
    {
        const bool hot = g_mtp_hot_on && w.hot_map;
        if (hot) pdl_launch(k_fill_f, (B * VL() + 255) / 256, 256, 0, st, s.logits, B * VL(), -INFINITY);
        const int blocks = ((hot ? w.hot.rows : w.head.rows) * 32 + 255) / 256;
        switch (B) {
#define CASE(k) case k: if (hot) pdl_launch((k_q4_rows_map<k>), blocks, 256, 0, st, w.hot, s.u, s.logits, VL(), (const int*)w.hot_map); \
                        else pdl_launch((k_q4_rows<k>), blocks, 256, 0, st, w.head, s.u, s.logits, VL()); break;
            CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
#undef CASE
        }
    }
}

static std::map<int, std::vector<Segment>> g_mtp_graph;  // key: rows * 16 + segments

// MTP head over several sequences: hidden rows (in segment order), tokens and explicit positions per segment.
static void mtp_forward(const Model& m, State& state, Scratch& s, const bf16* hidden, const std::vector<SegIn>& segs, cudaStream_t st) {
    const int T = prepare(m, state, s, segs, false, st);
    s.lazy = false; s.nseg = (int)segs.size();
    if (hidden != s.mhin) CK(cudaMemcpyAsync(s.mhin, hidden, (size_t)T * HH * 2, cudaMemcpyDeviceToDevice, st));
    if (!g_use_graphs || s.prompt) { g_big_gemm = s.prompt && T > g_gemm_rows; mtp_layers(m, state, s, T, st); g_big_gemm = false; return; }
    auto& gr = g_mtp_graph[T * 16 + s.nseg];
    if (gr.empty()) capture_segments(gr, st, [&] { mtp_layers(m, state, s, T, st); });
    replay(gr, st);
}
static void mtp_forward(const Model& m, State& state, Scratch& s, const bf16* hidden, const int* toks, int pos0, int T, cudaStream_t st) {
    mtp_forward(m, state, s, hidden, std::vector<SegIn>{{state.cur, toks, T, pos0}}, st);
}

// Logits gathered from all GPUs are laid out [W][T][VL]; element i of row t is at seg i/VL.
__device__ __forceinline__ float glogit(const float* g, int t, int T, int VLn, int i) {
    return g[((size_t)(i / VLn) * T + t) * VLn + i % VLn];
}

// Draft-head training data: top-20 of one target logits row (bf16-rounded, as the sampler sees them) and
// its log-sum-exp. out: ids [20] int32, logits [20] fp32, lse fp32 (164 bytes per row). One block per row.
constexpr int DK = 20;
__global__ void k_top20(const float* __restrict__ g, int T, int VLn, char* __restrict__ out) {
    const int t = blockIdx.x;
    __shared__ float sv[256 * DK]; __shared__ int si[256 * DK]; __shared__ float sh[32];
    float v[DK]; int id[DK];
#pragma unroll
    for (int k = 0; k < DK; k++) { v[k] = -INFINITY; id[k] = -1; }
    float mx = -INFINITY;
    for (int i = threadIdx.x; i < VOCAB; i += blockDim.x) {
        float x = rb(glogit(g, t, T, VLn, i)); mx = fmaxf(mx, x);
        if (x > v[DK - 1]) {
            int k = DK - 1;
            while (k > 0 && v[k - 1] < x) { v[k] = v[k - 1]; id[k] = id[k - 1]; k--; }
            v[k] = x; id[k] = i;
        }
    }
    float m = warp_max(mx);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = m;
    __syncthreads();
    m = sh[0]; for (int w = 1; w < (int)blockDim.x / 32; w++) m = fmaxf(m, sh[w]);
    __syncthreads();
    float se = 0.f;
    for (int i = threadIdx.x; i < VOCAB; i += blockDim.x) se += __expf(rb(glogit(g, t, T, VLn, i)) - m);
    se = block_sum(se, sh);
#pragma unroll
    for (int k = 0; k < DK; k++) { sv[threadIdx.x * DK + k] = v[k]; si[threadIdx.x * DK + k] = id[k]; }
    __syncthreads();
    if (threadIdx.x == 0) {
        int* oi = (int*)(out + (size_t)t * 164); float* ov = (float*)(oi + DK);
        int ptr[256]; for (int j = 0; j < (int)blockDim.x; j++) ptr[j] = 0;  // per-thread lists are sorted
        for (int k = 0; k < DK; k++) {
            int bj = -1; float bv = -INFINITY; int bi = 0x7fffffff;
            for (int j = 0; j < (int)blockDim.x; j++) {
                if (ptr[j] >= DK) continue;
                float x = sv[j * DK + ptr[j]]; int xi = si[j * DK + ptr[j]];
                if (xi >= 0 && (x > bv || (x == bv && xi < bi))) { bv = x; bi = xi; bj = j; }
            }
            if (bj < 0) { oi[k] = -1; ov[k] = -INFINITY; continue; }
            oi[k] = bi; ov[k] = bv; ptr[bj]++;
        }
        ov[DK] = m + logf(se);
    }
}

// logprob statistics of one logits row (bf16-rounded logits, fp32 softmax)
__global__ void k_row_stats(const float* __restrict__ g, int t, int T, int VLn, int target, float* out /*[5]: lp_target, id1, lp1, id2, lp2*/) { pdl_enter();
    __shared__ float sv[256]; __shared__ int si[256]; __shared__ float sh[32];
    float mx = -INFINITY, b1 = -INFINITY, b2 = -INFINITY; int i1 = -1, i2 = -1;
    for (int i = threadIdx.x; i < VOCAB; i += blockDim.x) {
        float v = rb(glogit(g, t, T, VLn, i)); mx = fmaxf(mx, v);
        if (v > b1 || (v == b1 && i < i1)) { b2 = b1; i2 = i1; b1 = v; i1 = i; }
        else if (v > b2 || (v == b2 && i < i2)) { b2 = v; i2 = i; }
    }
    float m = warp_max(mx);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = m;
    __syncthreads();
    m = sh[0]; for (int w = 1; w < (int)blockDim.x / 32; w++) m = fmaxf(m, sh[w]);
    __syncthreads();
    float se = 0.f;
    for (int i = threadIdx.x; i < VOCAB; i += blockDim.x) se += __expf(rb(glogit(g, t, T, VLn, i)) - m);
    se = block_sum(se, sh);
    float lse = m + logf(se);
    __shared__ int win;
    sv[threadIdx.x] = b1; si[threadIdx.x] = i1;
    __syncthreads();
    if (threadIdx.x == 0) {
        float v1 = -INFINITY; int j1 = -1;
        for (int k = 0; k < (int)blockDim.x; k++) if (sv[k] > v1 || (sv[k] == v1 && si[k] < j1)) { v1 = sv[k]; j1 = si[k]; }
        win = j1; out[1] = j1; out[2] = v1 - lse;
        out[0] = target >= 0 ? rb(glogit(g, t, T, VLn, target)) - lse : 0.f;
    }
    __syncthreads();
    // second best: the winner's thread contributes its own second best
    bool is_win = (i1 == win);
    sv[threadIdx.x] = is_win ? b2 : b1; si[threadIdx.x] = is_win ? i2 : i1;
    __syncthreads();
    if (threadIdx.x == 0) {
        float v2 = -INFINITY; int j2 = -1;
        for (int k = 0; k < (int)blockDim.x; k++) if (sv[k] > v2 || (sv[k] == v2 && si[k] < j2)) { v2 = sv[k]; j2 = si[k]; }
        out[3] = j2; out[4] = v2 - lse;
    }
}

// Argmax of local logits rows (bf16-rounded values, lower index wins ties), one block per row:
// out[row] = {value, global index}.
__global__ void k_argmax_local(const float* __restrict__ logits, int VLn, int base, float* out) { pdl_enter();
    __shared__ float sv[1024]; __shared__ int si[1024];
    logits += (size_t)blockIdx.x * VLn; out += 2 * blockIdx.x;
    float b = -INFINITY; int bi = 0;
    for (int i = threadIdx.x; i < VLn; i += blockDim.x) { float v = rb(logits[i]); if (v > b) { b = v; bi = i; } }
    sv[threadIdx.x] = b; si[threadIdx.x] = bi;
    __syncthreads();
    for (int o = blockDim.x / 2; o; o >>= 1) {
        if (threadIdx.x < o) { float v = sv[threadIdx.x + o]; int i = si[threadIdx.x + o];
            if (v > sv[threadIdx.x] || (v == sv[threadIdx.x] && i < si[threadIdx.x])) { sv[threadIdx.x] = v; si[threadIdx.x] = i; } }
        __syncthreads();
    }
    if (threadIdx.x == 0) { out[0] = sv[0]; out[1] = (float)(si[0] + base); }
}

// Make logits rows t0 .. t0+n-1 exact where it matters: k = 1 (argmax), k = top_k (top-k sampling),
// k = 0 (whole row, e.g. top-p over the full vocabulary).
static const Model* g_model = nullptr;
// Survivor statistics (QE_LAZY_STATS): per-row counts of the previous step's passes, read at the next forward()
// (their device-to-host copies completed with that step's host synchronisation). Class 0: k = 1, class 1: k > 1.
struct HeadPend { const int* h; int c, cls; };
static std::vector<HeadPend> g_hpend; static std::vector<int> g_hsv[2];
static long g_hs_rows[2] = {0, 0}, g_hs_next = 0, g_chk_rows = 0, g_chk_tokens = 0; static double g_hs_sum[2] = {0, 0};
static void head_stats_collect() {
    if (g_hpend.empty()) return;
    for (auto& p : g_hpend)
        for (int i = 0; i < p.c; i++) { g_hs_rows[p.cls]++; g_hs_sum[p.cls] += p.h[i]; if (g_hsv[p.cls].size() < ((size_t)1 << 22)) g_hsv[p.cls].push_back(p.h[i]); }
    g_hpend.clear();
    if (g_hs_rows[0] + g_hs_rows[1] < g_hs_next) return;
    g_hs_next = g_hs_rows[0] + g_hs_rows[1] + g_lazy_stats;
    for (int c = 0; c < 2; c++) {
        if (g_hsv[c].empty()) continue;
        std::vector<int> v = g_hsv[c]; std::sort(v.begin(), v.end());
        auto q = [&](double f) { return v[std::min(v.size() - 1, (size_t)(f * v.size()))]; };
        fprintf(stderr, "rank %d lazy head %s (%d bits): rows %ld, survivors of %d: mean %.1f, median %d, p90 %d, p99 %d, max %d\n", g_rank, c ? "k>1" : "k=1",
                c ? g_lazy_bk : g_lazy_b1, g_hs_rows[c], VL(), g_hs_sum[c] / g_hs_rows[c], q(0.5), q(0.9), q(0.99), v.back());
    }
    if (g_lazy_check) fprintf(stderr, "rank %d QE_LAZY_CHECK: %ld rows and %ld selected tokens compared with the full head, no difference\n", g_rank, g_chk_rows, g_chk_tokens);
}
// Approximate logits of c rows from the 4- or 6-bit copy.
static void head_prepass(const Model& m, int bits, const bf16* x, float* y, int c, cudaStream_t st) {
    const int blocks = (VL() * 32 + 255) / 256;
    for (int m0 = 0; m0 < c; m0 += 8) {
        const int M = std::min(8, c - m0);
        const bf16* xm = x + (size_t)m0 * H; float* ym = y + (size_t)m0 * VL();
        switch (M) {
#define CASE(k) case k: if (bits == 6) pdl_launch((k_q6_rows<k>), blocks, 256, 0, st, m.head6, xm, ym, VL()); \
                        else pdl_launch((k_q4_rows<k>), blocks, 256, 0, st, m.mtp.head, xm, ym, VL()); break;
            CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
#undef CASE
        }
    }
}
// QE_LAZY_CHECK: rows a .. a+c-1 (final) against the full head, kept in s.chk for the selected-token checks.
static void head_check(Scratch& s, int a, int c, cudaStream_t st) {
    float* lg = s.logits + (size_t)a * VL(); float* full = s.chk + (size_t)a * VL();
    gemv(g_model->lm_head, s.u + (size_t)a * H, H, full, VL(), VL(), H, c, st);
    CK(cudaMemsetAsync(s.bad, 0, 16, st));
    k_head_check<<<(VL() + 255) / 256, 256, 0, st>>>(lg, full, VL(), VL(), c, s.thr + a, s.bad);
    int h[4]; CK(cudaMemcpyAsync(h, s.bad, 16, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st));
    g_chk_rows += c;
    if (h[0] || h[1]) {
        fprintf(stderr, "rank %d QE_LAZY_CHECK FAILED: %d kept logits differ from the full head, %d dropped tokens reach the threshold (e.g. row %d, local token %d)\n",
                g_rank, h[0], h[1], a + h[2], h[3]);
        exit(3);
    }
}
static void refine(Scratch& s, int t0, int n, int k, cudaStream_t st) {
    if (!s.lazy) return;
    const Model& m = *g_model;
    const int bits = k <= 0 || k > g_lazy_kmax ? 0 : (k == 1 ? g_lazy_b1 : g_lazy_bk);
    for (int i = 0; i < n;) {
        if (s.refined[t0 + i]) { i++; continue; }
        int j = i; while (j < n && !s.refined[t0 + j] && j - i < HEAD_ROWS) j++;
        const int a = t0 + i, c = j - i;
        const bf16* x = s.u + (size_t)a * H; float* lg = s.logits + (size_t)a * VL();
        if (!bits) {
            gemv(m.lm_head, x, H, lg, VL(), VL(), H, c, st);
            if (s.chk) CK(cudaMemcpyAsync(s.chk + (size_t)a * VL(), lg, (size_t)c * VL() * 4, cudaMemcpyDeviceToDevice, st));
        } else {
            const int am = 2 * k + 2, own = c * am;                       // anchors per row and rank
            const bool comm = g_world > 1 && !g_no_comm;
            const int W = comm ? g_world : 1, nx = (W * own + 7) & ~7;   // exchanged floats (multiple of 8: rx_sum)
            head_prepass(m, bits, x, lg, c, st);
            k_head_anchor<<<c, 1024, 0, st>>>(lg, VL(), VL(), am, s.uidx, s.umask, s.ucount);
            if (comm) CK(cudaMemsetAsync(s.xa, 0, (size_t)nx * 4, st));
            k_head_exact<<<std::min(64, (own + 7) / 8), 256, 0, st>>>(m.lm_head, x, s.uidx, s.umask, s.ucount, s.xa + (comm ? (size_t)g_rank * own : 0), 0, true);
            if (comm) sum_peer(s.xa, nx, st);  // each rank's part + zeros: both ranks hold every anchor
            k_head_thr<<<c, 256, 0, st>>>(s.xa, W, c, am, k, s.thr + a, s.nsurv + a, s.ucount);
            k_head_survive<<<(VL() + 255) / 256, 256, 0, st>>>(lg, VL(), VL(), c, bits == 6 ? m.lm_rn6 : m.lm_rn, s.xnorm + a, s.thr + a,
                                                               g_lazy_fault, s.uidx, s.umask, s.ucount, s.nsurv + a);
            k_head_exact<<<64, 256, 0, st>>>(m.lm_head, x, s.uidx, s.umask, s.ucount, lg, VL(), false);
            if (g_lazy_stats) {
                CK(cudaMemcpyAsync(s.h_nsurv + a, s.nsurv + a, c * 4, cudaMemcpyDeviceToHost, st));
                g_hpend.push_back({s.h_nsurv + a, c, k == 1 ? 0 : 1});
            }
            if (s.chk) head_check(s, a, c, st);
        }
        for (int q = i; q < j; q++) s.refined[t0 + q] = 1;
        i = j;
    }
}

// Mass of a draft row relative to its maximum, at temperature 1 / inv_t: the draft head's own probability
// of its argmax is 1 / mass. Only used for a single argmax draft; argmax and tie breaking are unchanged.
__global__ void k_draft_mass(const float* logits, int width, float* pair, float inv_t) {
    __shared__ float sums[256];
    float sum = 0.f;
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        sum += __expf((rb(logits[i]) - pair[0]) * inv_t);
    sums[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (threadIdx.x < stride) sums[threadIdx.x] += sums[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) pair[2] = sums[0];
}

// The confidence, and the gate decisions taken from it in serve_batched (continue the chain or not, keep a
// draft or not), are computed by each rank on its own, in host arithmetic, from host[]: values that are
// bit-identical on both ranks (one ncclAllGather). The decisions are therefore the same on both ranks
// under one remaining assumption: the same host code computes them on both nodes, i.e. the same
// compiled binary (same order of operations, same contraction), the same libm (std::exp here, std::pow
// in DraftRate::best) and CPUs for which that libm takes the same path. The start-up handshake checks
// the build identifier and the glibc version; the CPUs are the two GB10 of the pair. A decision taken
// by one rank and sent to the other would cost an exchange per draft. Instead a divergence is
// detected: before every step rank 0 sends a checksum of its sequences, last tokens and drafts
// (sched_sum, serve.cuh) and the other rank stops with an error if its own differs.
static int confident_draft(Scratch& s, float& confidence, cudaStream_t st, float inv_t = 1.f) {
    refine(s, 0, 1, 1, st);
    pdl_launch(k_argmax_local, 1, 1024, 0, st, s.logits, VL(), g_rank * VL(), s.amax);
    k_draft_mass<<<1, 256, 0, st>>>(s.logits, VL(), s.amax, inv_t);
    if (g_world > 1) NC(ncclAllGather(s.amax, s.gmax, 3, ncclFloat, g_comm, st));
    float host[3 * 8];
    CK(cudaMemcpyAsync(host, g_world > 1 ? s.gmax : s.amax, 3 * sizeof(float) * g_world, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    int best = 0;
    for (int i = 3; i < 3 * g_world; i += 3)
        if (host[i] > host[best] || (host[i] == host[best] && host[i+1] < host[best+1])) best = i;
    double mass = 0;
    for (int i = 0; i < 3 * g_world; i += 3)
        mass += host[i+2] * std::exp((double(host[i]) - host[best]) * inv_t);
    confidence = mass >= 1 ? float(1 / mass) : 0.f;
    return int(host[best+1]);
}

// Greedy next tokens of rows t0 .. t0+n-1, agreed by every GPU (one exchange, one host sync).
static std::vector<int> argmax_rows(Scratch& s, const float* lg, int n, cudaStream_t st);
static std::vector<int> next_tokens(Scratch& s, int t0, int n, cudaStream_t st) {
    refine(s, t0, n, 1, st);
    std::vector<int> out = argmax_rows(s, s.logits + (size_t)t0 * VL(), n, st);
    if (s.chk && s.lazy) {  // QE_LAZY_CHECK: the same selection on the full head's rows
        const std::vector<int> full = argmax_rows(s, s.chk + (size_t)t0 * VL(), n, st);
        for (int t = 0; t < n; t++)
            if (full[t] != out[t]) { fprintf(stderr, "rank %d QE_LAZY_CHECK FAILED: row %d argmax %d, full head %d\n", g_rank, t0 + t, out[t], full[t]); exit(3); }
        g_chk_tokens += n;
    }
    return out;
}
static std::vector<int> argmax_rows(Scratch& s, const float* lg, int n, cudaStream_t st) {
    pdl_launch(k_argmax_local, n, 1024, 0, st, lg, VL(), g_rank * VL(), s.amax);
    if (g_world > 1) NC(ncclAllGather(s.amax, s.gmax, 2 * n, ncclFloat, g_comm, st));
    else CK(cudaMemcpyAsync(s.gmax, s.amax, 8 * n, cudaMemcpyDeviceToDevice, st));
    float h[2 * DMAX * 8]; CK(cudaMemcpyAsync(h, s.gmax, 8 * n * g_world, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st));
    std::vector<int> out(n);
    for (int t = 0; t < n; t++) {
        float bv = h[2 * t]; int bi = (int)h[2 * t + 1];
        for (int r = 1; r < g_world; r++) {
            float v = h[(r * n + t) * 2]; int i = (int)h[(r * n + t) * 2 + 1];
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
        out[t] = bi;
    }
    return out;
}
static int next_token(Scratch& s, int t, cudaStream_t st) { return next_tokens(s, t, 1, st)[0]; }

#include "serve.cuh"
#include "handshake.cuh"
#include "watchdog.cuh"

#ifdef QE_KT
// QE_BENCH_VAR="base,kt,kt+grx,kt+nocomm,...": target step cost per variant and T in one process (both ranks
// must get the same list). kt: device timestamps on, dumped per step to QE_KT_OUT/kt_r<rank>_<i><var>_T<T>.bin
// (per step: n, n x {start, end}, n x {rx publish, rx flag seen}) with the labels in .lab.
// grx: QE_GRAPH_RX=1; nocomm: QE_NO_COMM (wrong results, timing only); nopdl: QE_PDL=0; rxb1: one k_rx block.
static void kt_bench(const Model& m, State& state, Scratch& s, cudaStream_t st, const std::vector<int>& prompt,
                     const std::vector<int>& toks, const std::vector<int>& Ts, int reps) {
    std::stringstream vs(getenv("QE_BENCH_VAR")); std::string v; int vi = 0;
    const std::string dir = getenv("QE_KT_OUT") ? getenv("QE_KT_OUT") : ".";
    const bool pdl0 = g_pdl; const int rxb0 = g_rx_blocks;
    std::vector<unsigned long long> ts(2 * KT_MAX), rx(2 * KT_MAX);
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto msd = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    while (std::getline(vs, v, ',')) {
        auto has = [&](const char* k) { return v.find(k) != std::string::npos; };
        const unsigned on = has("kt") ? 1 : 0, zero = 0;
        g_fuse_moe = has("fsd") ? 3 : has("fsh") ? 2 : has("fmoe") ? 1 : 0; trim_plan = has("trim");
        g_inline_rx = has("grx"); g_no_comm = has("nocomm"); g_pdl = pdl0 && !has("nopdl"); g_rx_blocks = has("rxb1") ? 1 : rxb0;
        CK(cudaStreamSynchronize(st));
        for (auto& gl : g_graph) for (auto& g : gl) g.clear();
        CK(cudaMemcpyToSymbol(kt_on, &on, 4));
        g_kt_rec = on != 0;
        for (int T : Ts) {
            reset_state(state);
            for (size_t p0 = 0; p0 < prompt.size(); p0 += MAXT) forward(m, state, s, prompt.data() + p0, (int)std::min<size_t>(MAXT, prompt.size() - p0), st);
            for (int w = 0; w < 10; w++) { forward(m, state, s, toks.data(), T, st); next_tokens(s, 0, T, st); }
            if (has("chain")) {  // draft chain of T links as served (greedy picks, host round trip per link), and one MTP link on the GPU alone
                const int pos = (int)prompt.size() + 16; std::vector<int> d;
                cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
                for (int w = 0; w < 5; w++) { forward(m, state, s, toks.data(), 1, st); draft_chain(m, state, s, 0, pos, T, d, st); }
                double tc = 0, tg = 0; float g1 = 0;
                for (int r = 0; r < reps; r++) {
                    forward(m, state, s, toks.data(), 1, st); next_tokens(s, 0, 1, st);
                    auto a = now(); draft_chain(m, state, s, 0, pos, T, d, st); auto b = now(); tc += msd(a, b);
                    CK(cudaEventRecord(e0, st)); mtp_forward(m, state, s, s.mhin, &d.back(), pos, 1, st); CK(cudaEventRecord(e1, st));
                    CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&g1, e0, e1)); tg += g1;
                    next_token(s, 0, st);
                }
                double th = 0;  // the MTP's 4-bit head alone (one row), as launched at the end of mtp_layers
                for (int r = 0; r < reps; r++) {
                    const int blocks = (m.mtp.head.rows * 32 + 255) / 256;
                    CK(cudaEventRecord(e0, st)); pdl_launch((k_q4_rows<1>), blocks, 256, 0, st, m.mtp.head, s.u, s.logits, VL()); CK(cudaEventRecord(e1, st));
                    CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&g1, e0, e1)); th += g1;
                }
                fprintf(stderr, "rank %d var %d %s K=%d: chain %.3f ms (first pick + K-1 links), one MTP link on the GPU %.3f ms, its 4-bit head alone %.3f ms\n",
                        g_rank, vi, v.c_str(), T, tc / reps, tg / reps, th / reps);
                CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
                continue;
            }
            FILE* f = nullptr;
            if (on) {
                char p[512]; snprintf(p, sizeof p, "%s/kt_r%d_%d%s_T%d.bin", dir.c_str(), g_rank, vi, v.c_str(), T); f = fopen(p, "wb");
                snprintf(p, sizeof p, "%s/kt_r%d_%d%s_T%d.lab", dir.c_str(), g_rank, vi, v.c_str(), T);
                if (FILE* l = fopen(p, "w")) { for (auto& x : g_kt_labv[T]) fprintf(l, "%s %d\n", x.name, x.layer); fclose(l); }
            }
            double tf = 0, tn = 0, tmin = 1e9; unsigned n = 0; g_kt_prep = g_kt_replay = 0;
            for (int r = 0; r < reps; r++) {
                if (on) CK(cudaMemcpyToSymbol(kt_n, &zero, 4));
                auto a = now(); forward(m, state, s, toks.data(), T, st); auto b = now(); next_tokens(s, 0, T, st); auto c = now();
                tf += msd(a, b); tn += msd(b, c); tmin = std::min(tmin, msd(a, c));
                if (on && f) {
                    CK(cudaMemcpyFromSymbol(&n, kt_n, 4)); n = std::min(n, KT_MAX);
                    CK(cudaMemcpyFromSymbol(ts.data(), kt_ts, (size_t)n * 16)); CK(cudaMemcpyFromSymbol(rx.data(), kt_rx, (size_t)n * 16));
                    fwrite(&n, 4, 1, f); fwrite(ts.data(), 16, n, f); fwrite(rx.data(), 16, n, f);
                }
            }
            if (f) fclose(f);
            fprintf(stderr, "rank %d var %d %s T=%d: %.3f ms/step (min %.3f; enqueue %.3f = prepare %.3f + replay %.3f; wait+select %.3f), kernels %u, labels %zu, segments %zu\n",
                    g_rank, vi, v.c_str(), T, (tf + tn) / reps, tmin, tf / reps, g_kt_prep / reps, g_kt_replay / reps, tn / reps, n, g_kt_labv[T].size(), g_graph[lazy_rows(T) ? 1 : 0][T].size());
        }
        vi++;
    }
}
#endif

static std::vector<int> read_tokens(const char* path) {
    std::vector<int> v; std::ifstream f(path); int x; while (f >> x) v.push_back(x); return v;
}

int main(int argc, char** argv) {
    if (argc >= 3 && std::string(argv[1]) == "ncclid") {  // qengine ncclid FILE
        ncclUniqueId id; NC(ncclGetUniqueId(&id));
        FILE* f = fopen(argv[2], "wb"); fwrite(&id, sizeof(id), 1, f); fclose(f);
        return 0;
    }
    std::string mode = argc > 1 ? argv[1] : "";
    if (argc < 3 || (mode != "serve" && argc < 4)) {
        fprintf(stderr, "usage: qengine serve MODEL_DIR | score|bench|spec|generate MODEL_DIR TOKENS [N] [K]\n"
                        "env: QE_WORLD, QE_RANK, QE_NCCL_ID, QE_CTRL_HOST, QE_CTRL_PORT, QE_MAX_CONTEXT\n");
        return 1;
    }
    signal(SIGPIPE, SIG_IGN);  // a peer or a front that went away: write() fails with a message instead of a silent kill
    if (getenv("QENGINE_NO_GRAPHS")) g_use_graphs = false;
    if (getenv("QE_WORLD")) g_world = atoi(getenv("QE_WORLD"));
    if (getenv("QE_RANK")) g_rank = atoi(getenv("QE_RANK"));
    if (getenv("QE_NO_COMM")) g_no_comm = true;
    if (getenv("QE_GEMV_ROWS")) g_gemv_rows = atoi(getenv("QE_GEMV_ROWS"));
    if (getenv("QE_PARITY_ROWS")) g_parity_rows = atoi(getenv("QE_PARITY_ROWS"));
    if (getenv("QE_BALANCE")) g_balance = atoi(getenv("QE_BALANCE")) != 0;
    if (getenv("QE_PROMPT_PARITY_ROWS")) g_prompt_parity_rows = atoi(getenv("QE_PROMPT_PARITY_ROWS"));
    if (getenv("QE_GEMM_ROWS")) g_gemm_rows = atoi(getenv("QE_GEMM_ROWS"));
    if (getenv("QE_PROMPT_OWN")) g_prompt_own = atoi(getenv("QE_PROMPT_OWN")) != 0;
    if (getenv("QE_EXCHANGE")) g_exchange = atoi(getenv("QE_EXCHANGE")) != 0;
    if (getenv("QE_PREFETCH_MB")) g_pf_bytes = (size_t)atof(getenv("QE_PREFETCH_MB")) * (1u << 20);
    g_lazy_head = mode == "serve";  // default on when serving (measured and checked there), off in the offline modes
    if (getenv("QE_LAZY_HEAD")) {
        const int v = atoi(getenv("QE_LAZY_HEAD"));
        g_lazy_head = v != 0; if (v == 4) g_lazy_bk = 4; if (v == 6) g_lazy_b1 = 6;
    }
    if (mode == "score") g_lazy_head = false;  // scoring needs every logit
    if (getenv("QE_LAZY_MAXROWS")) g_lazy_maxrows = std::max(0, atoi(getenv("QE_LAZY_MAXROWS")));
    if (getenv("QE_LAZY_KMAX")) g_lazy_kmax = std::max(1, std::min((HEAD_AM - 2) / 2, atoi(getenv("QE_LAZY_KMAX"))));
    if (getenv("QE_LAZY_CHECK")) g_lazy_check = g_lazy_head ? atoi(getenv("QE_LAZY_CHECK")) : 0;
    if (getenv("QE_LAZY_STATS")) g_lazy_stats = g_lazy_head ? atol(getenv("QE_LAZY_STATS")) : 0;
    g_lazy_on = g_lazy_head;
    if (getenv("QE_ADAPTIVE")) g_adaptive = atoi(getenv("QE_ADAPTIVE")) != 0;
    if (getenv("QE_KCOST")) sscanf(getenv("QE_KCOST"), "%lf,%lf", &g_kc0, &g_kc1);
    if (getenv("QE_ATT_EXACT")) g_att_exact = atoi(getenv("QE_ATT_EXACT"));
    if (getenv("QE_SPLIT_ATTN")) g_split_attn = atoi(getenv("QE_SPLIT_ATTN")) != 0;
    if (getenv("QE_AUX_LAYERS")) sscanf(getenv("QE_AUX_LAYERS"), "%d,%d", &g_aux_l[0], &g_aux_l[1]);
    if (getenv("QE_MAX_CONTEXT")) MAXLEN = (atoi(getenv("QE_MAX_CONTEXT")) + 1023) / 1024 * 1024;
    g_prof = getenv("QE_PROF") ? atoi(getenv("QE_PROF")) : 0;
    if (g_prof >= 2) g_use_graphs = false;
    if (getenv("QE_SLOTS")) NSLOT = std::max(1, std::min(BMAX, atoi(getenv("QE_SLOTS"))));
    CK(cudaSetDevice(0));
    if (g_world > 1) {
        // Rank 0 creates the id (its process hosts the NCCL bootstrap root) and writes it to QE_NCCL_ID;
        // the other ranks wait for that file (the launcher copies it to them).
        ncclUniqueId id;
        const char* path = getenv("QE_NCCL_ID");
        if (!path) {  // no shared file: exchange the id over the control connection (services on each node)
            g_ctrl = control_connect();
            if (g_rank == 0) { NC(ncclGetUniqueId(&id)); write_all(g_ctrl, std::string((const char*)&id, sizeof(id))); }
            else read_exact(g_ctrl, &id, sizeof(id));
        } else if (g_rank == 0) {
            NC(ncclGetUniqueId(&id));
            std::string tmp = std::string(path) + ".tmp";
            FILE* f = fopen(tmp.c_str(), "wb"); fwrite(&id, sizeof(id), 1, f); fclose(f);
            rename(tmp.c_str(), path);
        } else {
            FILE* f = nullptr;
            for (int i = 0; i < 600 && !f; i++) { f = fopen(path, "rb"); if (!f) usleep(100000); }
            if (!f || fread(&id, sizeof(id), 1, f) != 1) { fprintf(stderr, "cannot read QE_NCCL_ID\n"); return 1; }
            fclose(f);
        }
        NC(ncclCommInitRank(&g_comm, g_world, id, g_rank));
        fprintf(stderr, "rank %d/%d: NCCL ready\n", g_rank, g_world);
        // QE_RDMA (default on; 0: NCCL exchanges only). rx_init never exits: when either rank cannot set the
        // exchange up or its self-test fails, both ranks agree to stay on NCCL (g_rx false on both).
        const bool rdma_requested = g_world == 2 && (!getenv("QE_RDMA") || atoi(getenv("QE_RDMA")) != 0);
        // Before anything else is exchanged: same build, same protocol, same settings on both ranks, or no start.
        hs_check(argc, argv, rdma_requested);
        if (rdma_requested) rx_init();
        // From here on a rank whose peer disappears exits instead of waiting for ever (watchdog.cuh).
        watchdog_start();
    }
    if (mode == "comm") {  // exchange latency only: qengine comm X X [reps]
        cudaStream_t cs; CK(cudaStreamCreate(&cs));
        int reps = argc > 4 ? atoi(argv[4]) : 2000;
        float* buf; CK(cudaMalloc(&buf, 1 << 22)); CK(cudaMemset(buf, 0, 1 << 22));
        if (g_rx) {  // RDMA exchange: correctness (own + peer) then latency
            for (size_t n : {2048ul, 6144ul, 16384ul, 65536ul}) {
                std::vector<float> h(n), r(n);
                for (int it = 0; it < 20; it++) {
                    for (size_t i = 0; i < n; i++) h[i] = (float)((i * 7 + it * 13 + g_rank * 1000003) % 9973) * 0.37f;
                    CK(cudaMemcpy(buf, h.data(), n * 4, cudaMemcpyHostToDevice));
                    rx_sum(buf, n, cs); CK(cudaStreamSynchronize(cs));
                    CK(cudaMemcpy(r.data(), buf, n * 4, cudaMemcpyDeviceToHost));
                    size_t bad = 0;
                    for (size_t i = 0; i < n; i++) {  // volatile: no host fma contraction of the expected sum
                        volatile float o = (float)((i * 7 + it * 13 + (1 - g_rank) * 1000003) % 9973) * 0.37f;
                        volatile float ex = h[i] + o;
                        if (r[i] != ex) bad++;
                    }
                    if (bad) {
                        fprintf(stderr, "rank %d rdma check n=%zu it=%d: %zu wrong\n", g_rank, n, it, bad);
                        int shown = 0;
                        for (size_t i = 0; i < n && shown < 6; i++) {
                            float o = (float)((i * 7 + it * 13 + (1 - g_rank) * 1000003) % 9973) * 0.37f;
                            if (r[i] != h[i] + o) { fprintf(stderr, "  i=%zu got %g own %g peer %g (got-own %g)\n", i, r[i], h[i], o, r[i] - h[i]); shown++; }
                        }
                        float* rbh = g_rx_rb + (size_t)(g_rx_seq % RX_SLOTS) * RX_SLOT_FLOATS;
                        size_t bad2 = 0;
                        for (size_t i = 0; i < n; i++) { float o = (float)((i * 7 + it * 13 + (1 - g_rank) * 1000003) % 9973) * 0.37f; if (rbh[i] != o) bad2++; }
                        fprintf(stderr, "  host view of the receive slot now: %zu wrong\n", bad2);
                        _exit(1);
                    }
                }
                for (int w = 0; w < 50; w++) rx_sum(buf, n, cs);
                CK(cudaStreamSynchronize(cs));
                auto c0 = std::chrono::steady_clock::now();
                for (int rr = 0; rr < reps; rr++) rx_sum(buf, n, cs);
                CK(cudaStreamSynchronize(cs));
                double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - c0).count() / reps;
                fprintf(stderr, "rank %d rdma exchange %zu floats: correct, %.1f us\n", g_rank, n, us);
            }
        }
        for (size_t n : {2048ul, 4096ul, 8192ul, 16384ul, 32768ul, 65536ul}) {
            for (int graph = 0; graph < 3; graph++) {
                if (graph == 2) {  // one exchange with the peer + local sum (one network hop)
                    float* rb = buf + (1 << 19);
                    auto ex = [&] {
                        NC(ncclGroupStart());
                        NC(ncclSend(buf, n, ncclFloat, 1 - g_rank, g_comm, cs)); NC(ncclRecv(rb, n, ncclFloat, 1 - g_rank, g_comm, cs));
                        NC(ncclGroupEnd());
                        k_add_f32<<<(n + 255) / 256, 256, 0, cs>>>(buf, rb, n);
                    };
                    for (int w = 0; w < 50; w++) ex();
                    CK(cudaStreamSynchronize(cs));
                    auto c0 = std::chrono::steady_clock::now();
                    for (int r = 0; r < reps; r++) ex();
                    CK(cudaStreamSynchronize(cs));
                    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - c0).count() / reps;
                    if (g_rank == 0) fprintf(stderr, "exchange %zu floats (send/recv + add): %.1f us\n", n, us);
                    continue;
                }
                cudaGraphExec_t ge = nullptr;
                if (graph) {  // 40 exchanges captured in one graph, as in a decoding step
                    cudaGraph_t g; CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeRelaxed));
                    for (int i = 0; i < 40; i++) NC(ncclAllReduce(buf, buf, n, ncclFloat, ncclSum, g_comm, cs));
                    CK(cudaStreamEndCapture(cs, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
                }
                for (int w = 0; w < 50; w++) NC(ncclAllReduce(buf, buf, n, ncclFloat, ncclSum, g_comm, cs));
                CK(cudaStreamSynchronize(cs));
                auto c0 = std::chrono::steady_clock::now();
                int count = 0;
                for (int r = 0; r < reps / 40; r++) {
                    if (graph) { CK(cudaGraphLaunch(ge, cs)); count += 40; }
                    else for (int i = 0; i < 40; i++) { NC(ncclAllReduce(buf, buf, n, ncclFloat, ncclSum, g_comm, cs)); count++; }
                }
                CK(cudaStreamSynchronize(cs));
                double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - c0).count() / count;
                if (g_rank == 0) fprintf(stderr, "allreduce %zu floats (%s): %.1f us\n", n, graph ? "graph" : "stream", us);
            }
        }
        fflush(stderr); _exit(0);
    }
    auto t0 = std::chrono::steady_clock::now();
    if (getenv("QE_LOAD_THREADS")) g_load_threads = std::max(1, std::min(16, atoi(getenv("QE_LOAD_THREADS"))));
    g_load_sum = getenv("QE_LOAD_SUM") && atoi(getenv("QE_LOAD_SUM")) == 1;
    st::Checkpoint ck(argv[2]);
    if (const char* mw = getenv("QE_MTP_WEIGHTS")) {  // draft head only: drafts are verified, the output is the target's
        ck.overlay(mw, "mtp.");
        fprintf(stderr, "draft head weights from %s\n", mw);
    }
    Model m = load_model(ck);
    g_model = &m;
    Scratch s = make_scratch();
    fuse_check_alloc();
    CK(cudaDeviceSynchronize());
    fprintf(stderr, "rank %d: x12 packed %.2f G weights, %zu escapes (%.4f %%)\n", g_rank, g_x12_weights / 1e9, g_x12_escapes, 100.0 * g_x12_escapes / std::max<size_t>(g_x12_weights, 1));
    fprintf(stderr, "rank %d: load: copies from the checkpoint %.1f s, x12 packing %.1f s (%d threads), device copies %.1f s, PLE heads %.1f s\n", g_rank, g_ld_copy, g_ld_pack, g_load_threads, g_ld_dev, g_ld_ple);
    if (g_load_sum) fprintf(stderr, "rank %d: packed weights checksum %016llx, PLE heads %016llx\n", g_rank, (unsigned long long)g_load_hash, (unsigned long long)g_ple_hash);
    fprintf(stderr, "rank %d: loaded in %.1f s, %.1f GB on device\n", g_rank,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), g_dev_bytes / 1e9);
    cudaStream_t st; CK(cudaStreamCreate(&st));
    agree(true, st);  // every rank loaded (rank 1 reads the checkpoint over the network and can finish later)
    if (g_world > 1) fprintf(stderr, "rank %d: all %d ranks loaded\n", g_rank, g_world);
    // Prompt chunks of QE_PREFILL_CHUNK tokens (default 1024) through the tensor-core GEMMs; 0 or <= 8 keeps
    // the decode kernels for prompts too.
    const int PC = prefill_chunk();
    Scratch pf;
    if ((mode == "serve" || mode == "spec") && PC > MAXT) { pf = make_scratch(std::min(PC, 1024), MAXT, true); g_pf = &pf; }

    if (mode == "serve") {
        serve(m, s, st);
    } else if (mode == "score") {
        // file: one sequence per line ("name id id id ..."); output (rank 0): name pos target lp id1 lp1 id2 lp2
        std::ifstream f(argv[3]); std::string line;
        float* dout; CK(cudaMalloc(&dout, 5 * 4));
        // QE_SCORE_CHUNK > 8 scores through the prompt (tensor-core GEMM) path
        const int SC = getenv("QE_SCORE_CHUNK") ? atoi(getenv("QE_SCORE_CHUNK")) : MAXT;
        Scratch sc = SC > MAXT ? make_scratch(SC, SC, true) : s;
        State state = make_state();
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            std::vector<int> toks; std::string name; { std::istringstream is(line); is >> name; int x; while (is >> x) toks.push_back(x); }
            reset_state(state);
            for (size_t p0 = 0; p0 < toks.size(); p0 += SC) {
                int T = (int)std::min<size_t>(SC, toks.size() - p0);
                forward(m, state, sc, toks.data() + p0, T, st);
                const float* g = sc.logits;
                if (g_world > 1) { NC(ncclAllGather(sc.logits, sc.glog, (size_t)T * VL(), ncclFloat, g_comm, st)); g = sc.glog; }
                if (g_rank != 0) continue;
                for (int t = 0; t < T; t++) {
                    size_t p = p0 + t;
                    int target = p + 1 < toks.size() ? toks[p + 1] : -1;
                    if (target < 0) continue;
                    k_row_stats<<<1, 256, 0, st>>>(g, t, T, VL(), target, dout);
                    float o[5]; CK(cudaMemcpyAsync(o, dout, 20, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st));
                    printf("%s %zu %d %.5f %d %.5f %d %.5f\n", name.c_str(), p + 1, target, o[0], (int)o[1], o[2], (int)o[3], o[4]);
                }
            }
            CK(cudaStreamSynchronize(st));
            fflush(stdout);
        }
    } else if (mode == "dump") {
        // Draft-head training data. file: one sequence per line ("name id id ..."); argv[4]: output prefix.
        // rank 0 writes PREFIX.hid (target hidden state rows fed to the MTP head, bf16 [rows][4*2048]),
        // PREFIX.top (k_top20 of the target's logits at each row) and PREFIX.idx ("name first_row rows").
        std::ifstream f(argv[3]); std::string line, pre = argc > 4 ? argv[4] : "dump";
        const int SC = getenv("QE_SCORE_CHUNK") ? atoi(getenv("QE_SCORE_CHUNK")) : 512;
        Scratch sc = make_scratch(SC, SC, true);
        State state = make_state();
        FILE *fh = nullptr, *ft = nullptr, *fi = nullptr, *fa = nullptr;
        std::vector<uint16_t> ha(sc.aux ? (size_t)2 * SC * H : 0), hai(ha.size());
        if (g_rank == 0 && sc.aux) fa = fopen((pre + ".aux").c_str(), "wb");  // [rows][2][H] bf16
        if (g_rank == 0) { fh = fopen((pre + ".hid").c_str(), "wb"); ft = fopen((pre + ".top").c_str(), "wb"); fi = fopen((pre + ".idx").c_str(), "w"); }
        char* dtop; CK(cudaMalloc(&dtop, (size_t)SC * 164));
        std::vector<char> htop((size_t)SC * 164); std::vector<uint16_t> hh((size_t)SC * HH);
        long rows = 0; int nseq = 0; auto t0 = std::chrono::steady_clock::now();
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            std::vector<int> toks; std::string name; { std::istringstream is(line); is >> name; int x; while (is >> x) toks.push_back(x); }
            if ((int)toks.size() > MAXLEN) toks.resize(MAXLEN);
            reset_state(state);
            for (size_t p0 = 0; p0 < toks.size(); p0 += SC) {
                int T = (int)std::min<size_t>(SC, toks.size() - p0);
                forward(m, state, sc, toks.data() + p0, T, st);
                const float* g = sc.logits;
                if (g_world > 1) { NC(ncclAllGather(sc.logits, sc.glog, (size_t)T * VL(), ncclFloat, g_comm, st)); g = sc.glog; }
                if (g_rank != 0) continue;
                k_top20<<<T, 256, 0, st>>>(g, T, VL(), dtop);
                CK(cudaMemcpyAsync(htop.data(), dtop, (size_t)T * 164, cudaMemcpyDeviceToHost, st));
                CK(cudaMemcpyAsync(hh.data(), sc.S, (size_t)T * HH * 2, cudaMemcpyDeviceToHost, st));
                if (fa) CK(cudaMemcpyAsync(ha.data(), sc.aux, (size_t)2 * SC * H * 2, cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));
                fwrite(hh.data(), 2, (size_t)T * HH, fh); fwrite(htop.data(), 1, (size_t)T * 164, ft);
                if (fa) {
                    for (int t = 0; t < T; t++) for (int a = 0; a < 2; a++)
                        memcpy(&hai[((size_t)t * 2 + a) * H], &ha[((size_t)a * SC + t) * H], H * 2);
                    fwrite(hai.data(), 2, (size_t)T * 2 * H, fa);
                }
            }
            CK(cudaStreamSynchronize(st));
            if (g_rank == 0) {
                fprintf(fi, "%s %ld %zu\n", name.c_str(), rows, toks.size()); rows += toks.size(); nseq++;
                if (nseq % 100 == 0) {
                    fflush(fh); fflush(ft); fflush(fi); if (fa) fflush(fa);
                    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    fprintf(stderr, "dump: %d sequences, %ld rows, %.0f rows/s\n", nseq, rows, rows / sec);
                }
            }
        }
        if (g_rank == 0) { fclose(fh); fclose(ft); fclose(fi); if (fa) fclose(fa); fprintf(stderr, "dump done: %d sequences, %ld rows\n", nseq, rows); }
    } else if (mode == "bench" && getenv("QE_GEMM_BENCH")) {
        // Dense matrices of a prompt chunk: tensor-core GEMM against GEMV, T rows (local, no exchange)
        const int T = atoi(getenv("QE_GEMM_BENCH"));
        bf16* xb = dalloc<bf16>((size_t)T * 8192); float* yb = dalloc<float>((size_t)T * 16384);
        k_rope_table<<<1, 32>>>(xb, 1);  // any non-zero input
        // each matrix type over every layer that has it (cold: the set is far larger than L2)
        using Get = const PW& (*)(const LayerW&);
        struct MT { const char* n; Get g; int kind; };  // kind 0: every layer, 1: GDN, 2: QSA
        std::vector<MT> mats = {{"hc.down", [](const LayerW& w) -> const PW& { return w.ahc.down; }, 0},
            {"hc.up", [](const LayerW& w) -> const PW& { return w.ahc.up; }, 0},
            {"gdn.in", [](const LayerW& w) -> const PW& { return w.gin; }, 1}, {"gdn.out", [](const LayerW& w) -> const PW& { return w.out; }, 1},
            {"qsa.in", [](const LayerW& w) -> const PW& { return w.qvk; }, 2}, {"qsa.o", [](const LayerW& w) -> const PW& { return w.o; }, 2},
            {"sh.gu", [](const LayerW& w) -> const PW& { return w.sgu; }, 0}, {"sh.down", [](const LayerW& w) -> const PW& { return w.sdown; }, 0},
            {"router", [](const LayerW& w) -> const PW& { return w.router; }, 0}};
        cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        for (auto& mt : mats) {
            std::vector<const PW*> ws;
            for (int l = 0; l < NL; l++) { const bool full = l % 4 == 3; if (mt.kind == 0 || (mt.kind == 1) != full) ws.push_back(&mt.g(m.L[l])); }
            double bytes = 0; for (auto* W : ws) bytes += (double)W->rows * W->K * 1.5;
            float us[2];
            for (int big = 0; big < 2; big++) {
                g_big_gemm = big;
                for (auto* W : ws) gemv(*W, xb, W->K, yb, W->rows, W->rows, W->K, T, st);
                CK(cudaEventRecord(a, st));
                for (int r = 0; r < 10; r++) for (auto* W : ws) gemv(*W, xb, W->K, yb, W->rows, W->rows, W->K, T, st);
                CK(cudaEventRecord(b, st)); CK(cudaEventSynchronize(b));
                float ms; CK(cudaEventElapsedTime(&ms, a, b)); us[big] = ms * 1000 / 10 / ws.size();
            }
            g_big_gemm = false;
            const PW& W = *ws[0];
            fprintf(stderr, "rank %d T=%d %-8s %6d x %5d (x%2zu): gemv %7.1f us (%5.0f GB/s), gemm %7.1f us (%5.0f GB/s)\n", g_rank, T, mt.n, W.rows, W.K, ws.size(),
                    us[0], bytes / ws.size() / us[0] / 1e3, us[1], bytes / ws.size() / us[1] / 1e3);
        }
        fflush(stderr); CK(cudaDeviceSynchronize()); exit(0);
    } else if (mode == "bench") {
        // Step cost of the target for T = 1..MAXT tokens and of one MTP row, after the prompt.
        std::vector<int> prompt = read_tokens(argv[3]);
        State state = make_state();
        int reps = argc > 4 ? atoi(argv[4]) : 30;
        std::vector<int> toks(prompt.begin(), prompt.begin() + std::min<size_t>(DMAX, prompt.size()));  // distinct tokens (distinct experts)
        while ((int)toks.size() < DMAX) toks.push_back(1000 + 37 * (int)toks.size());
        std::vector<int> Ts;  // QE_BENCH_T="1,2,8,16" or a single value; default 1..MAXT
        if (getenv("QE_BENCH_T")) { std::stringstream ss(getenv("QE_BENCH_T")); std::string x; while (std::getline(ss, x, ',')) Ts.push_back(std::min(DMAX, atoi(x.c_str()))); }
        else for (int T = 1; T <= MAXT; T++) Ts.push_back(T);
#ifdef QE_KT
        if (getenv("QE_BENCH_VAR")) { kt_bench(m, state, s, st, prompt, toks, Ts, reps); fflush(stderr); if (g_world > 1) { CK(cudaStreamSynchronize(st)); _exit(0); } return 0; }
#endif
        for (int T : Ts) {
            reset_state(state);
            for (size_t p0 = 0; p0 < prompt.size(); p0 += MAXT) forward(m, state, s, prompt.data() + p0, (int)std::min<size_t>(MAXT, prompt.size() - p0), st);
            for (int w = 0; w < 3; w++) { forward(m, state, s, toks.data(), T, st); next_tokens(s, 0, T, st); }
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; r++) { forward(m, state, s, toks.data(), T, st); next_tokens(s, 0, T, st); }
            double msv = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
            fprintf(stderr, "rank %d target T=%d: %.2f ms/step\n", g_rank, T, msv);
        }
        for (int w = 0; w < 3; w++) { mtp_forward(m, state, s, s.S, toks.data(), 100, 1, st); next_tokens(s, 0, 1, st); }
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; r++) { mtp_forward(m, state, s, s.S, toks.data(), 100, 1, st); next_tokens(s, 0, 1, st); }
        fprintf(stderr, "rank %d MTP T=1: %.2f ms/step\n", g_rank, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps);
    } else if (mode == "spec") {
        // Greedy decoding with MTP drafts verified by the target (output = the target's greedy sequence).
        std::vector<int> prompt = read_tokens(argv[3]);
        int N = argc > 4 ? atoi(argv[4]) : 128;
        int K = argc > 5 ? atoi(argv[5]) : 2;
        if (K < 1 || K + 1 > MAXT) { fprintf(stderr, "drafts per step must be 1..%d\n", MAXT - 1); return 1; }
        State state = make_state();
        GenStats gs;
        std::vector<int> out = generate_spec(m, state, s, prompt, N, K, st, gs, [](const int*, int) {}, [] { return false; });
        double sec = gs.decode_ms / 1000;
        if (g_rank == 0) { for (int t : out) printf("%d ", t); printf("\n"); }
        long steps = std::max(1L, gs.steps);
        fprintf(stderr, "rank %d spec K=%d: %zu tokens in %.3f s = %.2f tok/s, %ld steps, %.3f tokens/step, acceptance %.1f %%\n",
                g_rank, K, out.size() - 1, sec, (out.size() - 1) / sec, gs.steps, (double)(out.size() - 1) / steps,
                100.0 * gs.accepted / (steps * K));
        fprintf(stderr, "rank %d prefill %zu tokens: %.1f ms\n", g_rank, prompt.size(), gs.prefill_ms);
        fprintf(stderr, "rank %d per step: verify %.2f ms, MTP on accepted rows %.2f ms, draft chain %.2f ms\n", g_rank, gs.tv / steps, gs.tm / steps, gs.tc / steps);
    } else if (mode == "generate") {
        std::vector<int> prompt = read_tokens(argv[3]);
        int N = argc > 4 ? atoi(argv[4]) : 128;
        State state = make_state();
        int last = 0;
        for (size_t p0 = 0; p0 < prompt.size(); p0 += MAXT) {
            int T = (int)std::min<size_t>(MAXT, prompt.size() - p0);
            forward(m, state, s, prompt.data() + p0, T, st);
            last = T - 1;
        }
        int next = next_token(s, last, st);
        std::vector<int> out{next};
        auto g0 = std::chrono::steady_clock::now();
        std::vector<double> stamp;
        for (int i = 1; i < N; i++) {
            forward(m, state, s, &next, 1, st);
            next = next_token(s, 0, st);
            out.push_back(next);
            stamp.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - g0).count());
        }
        for (size_t i = 49; i < stamp.size(); i += 50)
            fprintf(stderr, "rank %d tokens %zu-%zu: %.2f ms/token\n", g_rank, i - 49, i, 1000 * (stamp[i] - (i >= 50 ? stamp[i - 50] : 0)) / 50);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - g0).count();
        if (g_rank == 0) { for (int x : out) printf("%d ", x); printf("\n"); }
        fprintf(stderr, "rank %d decode: %d tokens in %.3f s = %.2f tok/s (%.2f ms/token)\n", g_rank, N - 1, sec, (N - 1) / sec, 1000 * sec / (N - 1));
    }
    g_wd_stop = true;  // the work is done: the peer may leave first
    fflush(stdout);
    if (g_world > 1) { CK(cudaStreamSynchronize(st)); sparse_counts.flush(); fflush(stderr); _exit(0); }  // NCCL teardown can block on the peer
    return 0;
}
