// Speculative greedy generation and the persistent serving loop.
//
// generate_spec: the MTP head drafts K tokens, the target verifies K+1 tokens in one step and keeps
// the longest matching prefix. Every kernel computes a token the same way whatever the number of
// tokens in the step, so the output is bit-for-bit the target's own greedy sequence.
//
// serve: rank 0 reads requests on stdin and writes results on stdout (line protocol below); the other
// ranks receive each request from rank 0 over a TCP control connection and run the same generation.
// Protocol (one line each, token ids in decimal):
//   in : GEN <id> <max_new> <K> <temperature> <top_k> <top_p> <seed> <n> <tok_1> ... <tok_n>
//        start a generation (one at a time); temperature 0 = greedy
//        CANCEL <id>                                           stop it after the current step
//        PING                                                  -> PONG
//   out: READY <max_context>                                   once, when the model is loaded
//        TOK <id> <tok> ...                                    new tokens, after every step
//        END <id> <stop|length|cancel> <generated> <prompt> <prefill_ms> <decode_ms>
//        ERR <id> <message>
#pragma once
#include <arpa/inet.h>
#include <functional>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include "sampling.cuh"
#include "sparse14.cuh"
#include "depth14.cuh"

// Coupled drafts (QE_COUPLED_DRAFTS, off by default). The token of a sampled row does not depend on its draft
// (sampling.cuh), so the draft may be any guess of that token. With QE_COUPLED_DRAFTS=1, requests with
// temperature > 0 and 0 < top_k <= QC (others are unchanged) draw their tokens by the Gumbel-max rule with
// noise keyed by (seed, position, token id), and the draft is the argmax of the MTP head's own filtered
// distribution plus the same noise (k_draft_pick): target and head agree far more often than the target
// agrees with the head's argmax. The sampled law is still exactly p and the output is still a function of
// (prompt, parameters, seed) only, but it is ANOTHER function than with the switch off: a seed gives
// different text with and without QE_COUPLED_DRAFTS=1. Every rank must run with the same value.
// QE_COUPLED_DRAFTS=2 (comparison only): tokens drawn by the walk as with the switch off, draft = the walk
// in q with the same uniform; a weak coupling, same outputs as off.
static int g_coupled = getenv("QE_COUPLED_DRAFTS") ? atoi(getenv("QE_COUPLED_DRAFTS")) : 0;
struct GenStats { long steps = 0, accepted = 0, first = 0, drafted = 0, first_argmax = 0, ng_steps = 0, ng_drafted = 0, ng_accepted = 0; double prefill_ms = 0, decode_ms = 0, tv = 0, tm = 0, tc = 0; };
// QE_DRAFT_STATS=1: one stderr line per request on rank 0 (steps, drafts proposed, drafts accepted, steps whose
// first draft was accepted, steps whose first draft would have been accepted had it been the head's argmax,
// tokens, decode time)
static void draft_stats(const std::string& id, const GenStats& gs, size_t tokens, float temperature) {
    static const bool on = getenv("QE_DRAFT_STATS") && atoi(getenv("QE_DRAFT_STATS")) != 0;
    if (!on || g_rank != 0) return;
    fprintf(stderr, "DSTAT %s T %.3g steps %ld drafted %ld accepted %ld first %ld first_argmax %ld tokens %zu decode_ms %.1f ngram_steps %ld ngram_drafted %ld ngram_accepted %ld\n", id.c_str(), temperature,
            gs.steps, gs.drafted, gs.accepted, gs.first, gs.first_argmax, tokens, gs.decode_ms, gs.ng_steps, gs.ng_drafted, gs.ng_accepted);
}

// Sampled next tokens of rows t0 .. t0+n-1 (drafts[i] = proposed token for row i, or -1).
// Returns {token, accepted} per row; identical on every GPU (see sampling.cuh).
static int* g_samp = nullptr; static int* g_samp_h = nullptr;
// q of sampled drafts for the rows of a sampling launch (device copies, QC entries per row)
static int *g_qn = nullptr, *g_qt = nullptr; static float* g_qp = nullptr; static QD* g_qh = nullptr;
static bool upload_q(const QD* qd, int n, cudaStream_t st) {
    bool any = false;
    for (int i = 0; i < n && qd; i++) any |= qd[i].n > 0;
    if (!any) return false;
    if (!g_qn) { CK(cudaMalloc(&g_qn, DMAX * 4)); CK(cudaMalloc(&g_qt, DMAX * QC * 4)); CK(cudaMalloc(&g_qp, DMAX * QC * 4)); CK(cudaMallocHost(&g_qh, DMAX * sizeof(QD))); }
    static int hn[DMAX]; static int ht[DMAX * QC]; static float hp[DMAX * QC];
    for (int i = 0; i < n; i++) { hn[i] = qd[i].n; for (int k = 0; k < qd[i].n; k++) { ht[i * QC + k] = qd[i].tok[k]; hp[i * QC + k] = qd[i].p[k]; } }
    CK(cudaMemcpyAsync(g_qn, hn, n * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(g_qt, ht, (size_t)n * QC * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(g_qp, hp, (size_t)n * QC * 4, cudaMemcpyHostToDevice, st));
    return true;
}
static std::vector<std::pair<int, int>> sample_rows(Scratch& s, int t0, int n, const SampleParams& sp, const int* drafts,
                                                    int pos0, cudaStream_t st, const QD* qd = nullptr) {
    if (!g_samp) { CK(cudaMalloc(&g_samp, 4 * MAXT * 4)); CK(cudaMallocHost(&g_samp_h, 4 * MAXT * 4)); }
    const bool hq = upload_q(qd, n, st);
    refine(s, t0, n, sp.top_k > 0 ? std::min(sp.top_k, SAMPLE_CAND) : 0, st);
    const float* g = s.logits + (size_t)t0 * VL();
    if (g_world > 1) { NC(ncclAllGather(g, s.glog, (size_t)n * VL(), ncclFloat, g_comm, st)); g = s.glog; }
    int* h = g_samp_h;
    for (int i = 0; i < n; i++) { h[2 * MAXT + i] = drafts ? drafts[i] : -1; h[3 * MAXT + i] = pos0 + i; }
    CK(cudaMemcpyAsync(g_samp + 2 * MAXT, h + 2 * MAXT, 2 * MAXT * 4, cudaMemcpyHostToDevice, st));
    k_sample<<<n, 1024, 0, st>>>(g, n, VL(), sp, g_samp + 2 * MAXT, g_samp + 3 * MAXT, g_samp, nullptr,
                                 hq ? g_qn : nullptr, hq ? g_qt : nullptr, hq ? g_qp : nullptr, g_coupled == 1);
    CK(cudaMemcpyAsync(h, g_samp, 2 * n * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    std::vector<std::pair<int, int>> r(n);
    for (int i = 0; i < n; i++) r[i] = {h[2 * i], h[2 * i + 1]};
    if (s.chk && s.lazy) {  // QE_LAZY_CHECK: the same draw on the full head's rows
        const float* g2 = s.chk + (size_t)t0 * VL();
        if (g_world > 1) { NC(ncclAllGather(g2, s.glog, (size_t)n * VL(), ncclFloat, g_comm, st)); g2 = s.glog; }
        k_sample<<<n, 1024, 0, st>>>(g2, n, VL(), sp, g_samp + 2 * MAXT, g_samp + 3 * MAXT, g_samp, nullptr,
                                     hq ? g_qn : nullptr, hq ? g_qt : nullptr, hq ? g_qp : nullptr, g_coupled == 1);  // the rule in use
        CK(cudaMemcpyAsync(h, g_samp, 2 * n * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        for (int i = 0; i < n; i++)
            if (h[2 * i] != r[i].first || h[2 * i + 1] != r[i].second) {
                fprintf(stderr, "rank %d QE_LAZY_CHECK FAILED: sampled row %d: %d/%d, full head %d/%d\n", g_rank, t0 + i, r[i].first, r[i].second, h[2 * i], h[2 * i + 1]);
                exit(3);
            }
        g_chk_tokens += n;
    }
    return r;
}

// Sampling of several sequences of a shared step in one exchange and one launch: rows 0 .. r-1 with
// their own parameters, drafts and positions (rows of greedy sequences have temperature 0: skipped).
static int* g_bs = nullptr; static int* g_bs_h = nullptr; static SampleParams *g_bsp = nullptr, *g_bsp_h = nullptr;
static std::vector<std::pair<int, int>> sample_batch(Scratch& s, int r, const std::vector<SampleParams>& sp,
                                                     const std::vector<int>& drafts, const std::vector<int>& pos, cudaStream_t st,
                                                     const QD* qd, bool solo) {
    if (!g_bs) {
        CK(cudaMalloc(&g_bs, 4 * DMAX * 4)); CK(cudaMallocHost(&g_bs_h, 4 * DMAX * 4));
        CK(cudaMalloc(&g_bsp, DMAX * sizeof(SampleParams))); CK(cudaMallocHost(&g_bsp_h, DMAX * sizeof(SampleParams)));
    }
    const bool hq = upload_q(qd, r, st);
    int* h = g_bs_h;
    for (int i = 0; i < r; i++) { h[2 * DMAX + i] = drafts[i]; h[3 * DMAX + i] = pos[i]; g_bsp_h[i] = sp[i]; }
    CK(cudaMemcpyAsync(g_bs + 2 * DMAX, h + 2 * DMAX, 2 * DMAX * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(g_bsp, g_bsp_h, r * sizeof(SampleParams), cudaMemcpyHostToDevice, st));
    const bool narrow=solo && sparse_mode && s.lazy && g_world==2 && !g_no_comm &&
        r<=HEAD_ROWS && sp[0].top_k>=2 && sp[0].top_k<=std::min(QC,g_lazy_kmax) &&
        sp[0].temperature>=0.05f && sp[0].temperature<=5.f;
    if(narrow){
        if(sparse_mode==4) sparse_counts.checked+=r; else sparse_counts.timed+=r;
        if(!sparse_send) CK(cudaMalloc(&sparse_send, DMAX*64*sizeof(float)));
        sparse32<<<r,256,0,st>>>(s.logits,VL(),g_rank*VL(),g_bsp,s.uidx,s.umask,s.ucount,sparse_send);
        NC(ncclAllGather(sparse_send,s.glog,(size_t)r*64,ncclFloat,g_comm,st));
        sparse_pick<<<r,64,0,st>>>(s.glog,r,g_bsp,g_bs+2*DMAX,g_bs+3*DMAX,g_bs,
            hq?g_qn:nullptr,hq?g_qt:nullptr,hq?g_qp:nullptr,g_coupled==1);
    } else {
    const float* g = s.logits;
    if (g_world > 1) { NC(ncclAllGather(g, s.glog, (size_t)r * VL(), ncclFloat, g_comm, st)); g = s.glog; }
    k_sample<<<r, 1024, 0, st>>>(g, r, VL(), sp[0], g_bs + 2 * DMAX, g_bs + 3 * DMAX, g_bs, g_bsp,
                                 hq ? g_qn : nullptr, hq ? g_qt : nullptr, hq ? g_qp : nullptr, g_coupled == 1);
    }
    CK(cudaMemcpyAsync(h, g_bs, 2 * r * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    std::vector<std::pair<int, int>> out(r);
    for (int i = 0; i < r; i++) out[i] = {h[2 * i], h[2 * i + 1]};
    if(narrow && sparse_mode==4){
        NC(ncclAllGather(s.logits,s.glog,(size_t)r*VL(),ncclFloat,g_comm,st));
        k_sample<<<r,1024,0,st>>>(s.glog,r,VL(),sp[0],g_bs+2*DMAX,g_bs+3*DMAX,g_bs,g_bsp,
            hq?g_qn:nullptr,hq?g_qt:nullptr,hq?g_qp:nullptr,g_coupled==1);
        CK(cudaMemcpyAsync(h,g_bs,2*r*4,cudaMemcpyDeviceToHost,st));
        CK(cudaStreamSynchronize(st));
        for(int i=0;i<r;i++) if(out[i]!=std::make_pair(h[2*i],h[2*i+1])){
            fprintf(stderr,"sparse mismatch row %d\n",i); exit(3);
        }
    }
    if (s.chk && s.lazy) {  // QE_LAZY_CHECK: the same draws on the full head's rows
        const float* g2 = s.chk;
        if (g_world > 1) { NC(ncclAllGather(g2, s.glog, (size_t)r * VL(), ncclFloat, g_comm, st)); g2 = s.glog; }
        k_sample<<<r, 1024, 0, st>>>(g2, r, VL(), sp[0], g_bs + 2 * DMAX, g_bs + 3 * DMAX, g_bs, g_bsp,
                                     hq ? g_qn : nullptr, hq ? g_qt : nullptr, hq ? g_qp : nullptr, g_coupled == 1);  // the rule in use
        CK(cudaMemcpyAsync(h, g_bs, 2 * r * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        for (int i = 0; i < r; i++)
            if (sp[i].temperature > 0.f && (h[2 * i] != out[i].first || h[2 * i + 1] != out[i].second)) {
                fprintf(stderr, "rank %d QE_LAZY_CHECK FAILED: sampled row %d: %d/%d, full head %d/%d\n", g_rank, i, out[i].first, out[i].second, h[2 * i], h[2 * i + 1]);
                exit(3);
            }
        g_chk_tokens += r;
    }
    return out;
}

// Checksum of what a rank is about to run in the next step: (slot, last token, drafts) of each sequence.
// Rank 0 sends it with every step (STEP line, or agree() in the single-sequence loop) and the other
// rank compares it with its own: ranks whose schedules or tokens diverged stop at once with a
// message instead of exchanging partials of different steps (see confident_draft in engine.cu).
static uint32_t sched_mix(uint32_t h, int v) { h = (h ^ (uint32_t)v) * 16777619u; return h ^ (h >> 15); }
static uint32_t sched_sum(uint32_t h, int slot, int x, const std::vector<int>& d) {
    h = sched_mix(sched_mix(sched_mix(h, slot), x), (int)d.size());
    for (int t : d) h = sched_mix(h, t);
    return h;
}
static void sched_check(uint32_t mine, uint32_t rank0) {
    if (mine == rank0) return;
    fprintf(stderr, "rank %d: FATAL: this rank's next step (sequences, last tokens, drafts: checksum %08x) is not rank 0's (%08x): "
                    "the ranks diverged; exiting so that a supervisor restarts both ranks\n", g_rank, mine, rank0);
    fflush(stderr); _exit(1);
}

// Every rank calls this at the same points; rank 0's value wins. chk: schedule checksum, compared with rank 0's.
static int* g_flag_dev = nullptr;
static bool agree(bool local, cudaStream_t st, uint32_t chk = 0) {
    if (g_world == 1) return local;
    if (!g_flag_dev) CK(cudaMalloc(&g_flag_dev, 8));
    int v[2] = {local ? 1 : 0, (int)chk};
    CK(cudaMemcpyAsync(g_flag_dev, v, 8, cudaMemcpyHostToDevice, st));
    NC(ncclBroadcast(g_flag_dev, g_flag_dev, 2, ncclInt, 0, g_comm, st));
    CK(cudaMemcpyAsync(v, g_flag_dev, 8, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    if (g_rank != 0) sched_check(chk, (uint32_t)v[1]);
    return v[0] != 0;
}

static bf16* g_hbuf = nullptr; static size_t g_hbuf_rows = 0;
static Scratch* g_pf = nullptr;
static float* g_tlog = nullptr; static int g_tlog_row = 0, g_tlog_T = 1;  // last prompt's target logits row (clone_prompt)
static bool g_share = !getenv("QE_SHARE_PROMPT") || atoi(getenv("QE_SHARE_PROMPT")) != 0;  // prompt scratch (QE_PREFILL_CHUNK rows, tensor-core GEMM path); null = decode scratch

// Adaptive draft count (QE_ADAPTIVE, default on): each sequence tracks its draft acceptance rate alpha
// and drafts the k <= K_max that maximises expected tokens per unit of step time,
// (1 - alpha^(k+1)) / (1 - alpha) / (C0 + C1 k), with C0, C1 from QE_KCOST (ms, default 19.5,4.6).
// The draft count never changes the tokens: greedy rows take the argmax, and a sampled row's token is a
// function of (logits, seed, position) only (see sampling.cuh), so a seeded generation is the same
// whatever k, the row budget of a shared step (QE_BATCH_ROWS), the concurrency or the draft head. Only
// QE_SAMPLED_DRAFTS=1 (off by default) makes a sampled token depend on the draft.
static bool g_adaptive = true; static double g_kc0 = 19.5, g_kc1 = 4.6;
static double g_gate_pred = 0;  // sum of the predicted acceptance of gated drafts (QE_PREFIX_GATE=2), against g_acc
static double g_emit_ms = 0, g_commit_ms = 0; static long g_acc = 0, g_dr = 0, g_tok = 0, g_nsq = 0;
struct DraftRate {
    double acc = 0.6, att = 1.0;
    void update(int accepted, int drafted) { int tried = accepted + (accepted < drafted ? 1 : 0); acc = 0.95 * acc + accepted; att = 0.95 * att + tried; }
    // Decided by each rank on its own from host arithmetic (std::pow): see the note at confident_draft.
    int best(int kmax) const {
        if (!g_adaptive) return kmax;
        double a = std::min(0.999, acc / att), best = -1; int bk = 1;
        for (int k = 1; k <= kmax; k++) {
            double e = (1 - std::pow(a, k + 1)) / (1 - a) / (g_kc0 + g_kc1 * k);
            if (e > best) { best = e; bk = k; }
        }
        return bk;
    }
};

static int g_prof_rows = getenv("QE_PROF_ROWS") ? atoi(getenv("QE_PROF_ROWS")) : 8;
static long g_step_stats = getenv("QE_STEP_STATS") ? atol(getenv("QE_STEP_STATS")) : 0;
// QE_LAZY_AB="24x1,5x0,5x1,1x2" (test only, with QE_LAZY_HEAD): the lazy head is on (1), off (0) or on with an unsound
// bound (2), 3: + QE_SPARSE_SAMPLE=1, 4: + QE_SPARSE_SAMPLE=2, 5: + QE_TRIM=1, 6: 5 + QE_DEPTH_GATE=1, 7: 5 + QE_DEPTH_GATE=2;
// a plan overrides QE_SPARSE_SAMPLE, QE_TRIM and QE_DEPTH_GATE.
// bound (2, for QE_LAZY_CHECK) for that many admitted requests each; the last entry stays. Every rank counts the same
// admissions, so they switch together; a step never mixes modes for one request sequence admitted alone.
static void lazy_schedule() {
    static std::vector<std::pair<long, int>> plan; static bool init = false; static long count = 0;
    if (!init) {
        init = true;
        if (const char* e = getenv("QE_LAZY_AB")) { long n; int v, k = 0; while (sscanf(e, "%ldx%d%n", &n, &v, &k) == 2) { plan.push_back({n, v}); e += k; if (*e == ',') e++; else break; } }
    }
    if (plan.empty() || !g_lazy_head) return;
    if(count==8 || count==44) sparse_counts.flush();
    long c = count++; int v = plan.back().second;
    for (auto& p : plan) { if (c < p.first) { v = p.second; break; } c -= p.first; }
    depth_mode14=(v==6||v==7)?v:0; trim_plan=v==5||depth_mode14!=0; sparse_mode=trim_plan?3:(v==3||v==4?v:0); g_lazy_on = v != 0; g_lazy_fault = v == 2 ? 0.02f : 1.f;
}
// QE_FUSE_AB="8x0,8x2,..." and QE_DEPTH_THR_AB="8x2.5,8x1.5,..." (test only, same counting as QE_LAZY_AB): per admitted
// request, QE_FUSE_MOE = v & 3, QE_GRAPH_RX = (v >> 2) & 1 and the QE_MTP_HOT head = (v >> 3) & 1, or the depth-gate threshold. A change of the fusion
// value waits for the device, drops every captured graph (target and MTP) and recaptures on the next step.
static void ab_plan_step(const char* var, std::vector<std::pair<long, double>>& plan, bool& init, long& count, double& v) {
    if (!init) {
        init = true;
        if (const char* e = getenv(var)) { long n; double x; int k = 0; while (sscanf(e, "%ldx%lf%n", &n, &x, &k) == 2) { plan.push_back({n, x}); e += k; if (*e == ',') e++; else break; } }
    }
    if (plan.empty()) return;
    long c = count++; v = plan.back().second;
    for (auto& p : plan) { if (c < p.first) { v = p.second; break; } c -= p.first; }
}
static void fuse_schedule() {
    static std::vector<std::pair<long, double>> pf, pd; static bool inf = false, ind = false; static long cf = 0, cd = 0;
    double v = -1; ab_plan_step("QE_FUSE_AB", pf, inf, cf, v);
    if (v >= 0) {
        const int fm = (int)v & 3; const bool rx = ((int)v >> 2) & 1, hot = ((int)v >> 3) & 1;
        if (fm != g_fuse_moe || rx != g_inline_rx || hot != g_mtp_hot_on) {
            CK(cudaDeviceSynchronize());
            for (auto& gl : g_graph) for (auto& g : gl) { for (auto& x : g) CK(cudaGraphExecDestroy(x.exec)); g.clear(); }
            for (auto& kv : g_mtp_graph) for (auto& x : kv.second) CK(cudaGraphExecDestroy(x.exec));
            g_mtp_graph.clear();
            g_fuse_moe = fm; g_inline_rx = rx; g_mtp_hot_on = hot && g_model->mtp.hot_map;
        }
    }
    double t = -1; ab_plan_step("QE_DEPTH_THR_AB", pd, ind, cd, t);
    if (t >= 0) depth_thr14 = (float)t;
}
static bool g_qdraft = getenv("QE_SAMPLED_DRAFTS") && atoi(getenv("QE_SAMPLED_DRAFTS")) != 0;  // off by default: no gain measured at top-k 20 / top-p 0.95 (11/12/2026)
// 0: argmax draft; 1: sampled draft (QE_SAMPLED_DRAFTS: independent uniform, q sent to the verification);
// 2: walk-coupled draft; 3: Gumbel-coupled draft (g_coupled, declared above; it takes precedence)
static int stochastic(const SampleParams* sp) {
    if (!(g_qdraft || g_coupled) || !sp || sp->temperature <= 0.f || sp->top_k <= 0 || sp->top_k > QC) return 0;
    return g_coupled == 1 ? 3 : g_coupled ? 2 : 1;
}
// Drafts of MTP logits rows 0..n-1: argmax rows, or (stochastic rows) drawn from the MTP head's q, whose
// distribution is returned in qd[b] (sampled drafts only; a coupled draft is verified as a deterministic
// one: qd[b].n = 0). sps[b] / pos[b]: the row's sampling parameters and position.
static float *g_tk = nullptr, *g_tkg = nullptr; static int *g_dpi = nullptr, *g_dpi_h = nullptr; static SampleParams *g_dps = nullptr, *g_dps_h = nullptr;
static float *g_dpf_h = nullptr, *g_qpd = nullptr;
static std::vector<int> draft_tokens(Scratch& s, int n, const SampleParams* const* sps, const int* pos, QD* qd, cudaStream_t st) {
    bool any = false;
    for (int b = 0; b < n; b++) any |= stochastic(sps[b]) != 0;
    if (!any) { for (int b = 0; b < n; b++) { qd[b].n = 0; qd[b].alt = -1; } return next_tokens(s, 0, n, st); }
    if (!g_tk) {
        CK(cudaMalloc(&g_tk, (size_t)DMAX * QC * 2 * 4)); CK(cudaMalloc(&g_tkg, (size_t)2 * DMAX * QC * 2 * 4));
        CK(cudaMalloc(&g_dpi, (size_t)DMAX * (4 + QC) * 4)); CK(cudaMallocHost(&g_dpi_h, (size_t)DMAX * (4 + QC) * 4)); CK(cudaMalloc(&g_qpd, (size_t)DMAX * QC * 4));
        CK(cudaMalloc(&g_dps, DMAX * sizeof(SampleParams))); CK(cudaMallocHost(&g_dps_h, DMAX * sizeof(SampleParams)));
        CK(cudaMallocHost(&g_dpf_h, (size_t)DMAX * QC * 4));
    }
    int* hi = g_dpi_h;  // [pos n][stoch n] then outputs [tok n][qn n][qtok n*QC]
    for (int b = 0; b < n; b++) { hi[b] = pos[b]; hi[n + b] = stochastic(sps[b]); g_dps_h[b] = stochastic(sps[b]) ? *sps[b] : SampleParams{0.f, 0, 1.f, 0}; }
    CK(cudaMemcpyAsync(g_dpi, hi, 2 * n * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(g_dps, g_dps_h, n * sizeof(SampleParams), cudaMemcpyHostToDevice, st));
    k_topk_local<<<n, 1024, 0, st>>>(s.logits, VL(), g_rank * VL(), QC, g_tk);
    const float* gg = g_tk;
    if (g_world > 1) { NC(ncclAllGather(g_tk, g_tkg, (size_t)n * QC * 2, ncclFloat, g_comm, st)); gg = g_tkg; }
    int* o = g_dpi + 2 * n; float* qpd = g_qpd;
    k_draft_pick<<<(n + 31) / 32, 32, 0, st>>>(gg, g_world, n, QC, g_dps, g_dpi, g_dpi + n, o, o + n, o + 2 * n, qpd);
    CK(cudaMemcpyAsync(hi + 2 * n, o, (size_t)(2 + QC) * n * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(g_dpf_h, qpd, (size_t)n * QC * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    std::vector<int> out(n);
    for (int b = 0; b < n; b++) {
        out[b] = hi[2 * n + b]; qd[b].n = hi[3 * n + b]; qd[b].alt = hi[n + b] >= 2 ? hi[4 * n + b * QC] : -1;
        for (int k = 0; k < qd[b].n; k++) { qd[b].tok[k] = hi[4 * n + b * QC + k]; qd[b].p[k] = g_dpf_h[b * QC + k]; }
    }
    return out;
}

// Draft chain: the MTP logits of the last row are in s.logits row 0 and its state in s.S row last_row.
// Draft j proposes the token at position pos_next + j (+1 = the verification row's sampling position).
static void draft_chain(const Model& m, State& state, Scratch& s, int last_row, int pos_next, int K, std::vector<int>& d, cudaStream_t st,
                        const SampleParams* sp = nullptr, std::vector<QD>* qd = nullptr) {
    d.clear(); if (qd) qd->clear();
    auto one = [&](int j) {
        QD q; int p = pos_next + 1 + j;
        int t = stochastic(sp) && qd ? draft_tokens(s, 1, &sp, &p, &q, st)[0] : next_token(s, 0, st);
        d.push_back(t); if (qd) qd->push_back(q);
    };
    one(0);  // MTP logits: last row only, stored as row 0
    for (int j = 1; j < K; j++) {
        CK(cudaMemcpyAsync(s.mhin, s.S + (size_t)last_row * HH, HH * 2, cudaMemcpyDeviceToDevice, st));
        mtp_forward(m, state, s, s.mhin, &d.back(), pos_next + j - 1, 1, st);
        last_row = 0;
        one(j);
    }
}

// Prompt of the sequence in slot state.cur: returns the first generated token and fills the first drafts.
static int prefill_prompt(const Model& m, State& state, Scratch& s, const std::vector<int>& prompt, int K,
                          const SampleParams& sp, std::vector<int>& d, cudaStream_t st, std::vector<QD>* qd = nullptr) {
    const bool greedy = sp.temperature <= 0.f;
    reset_state(state);
    const int L = (int)prompt.size();
    Scratch& ps = g_pf ? *g_pf : s;
    const int CH = ps.T;
    if (g_hbuf_rows < (size_t)CH) { if (g_hbuf) CK(cudaFree(g_hbuf)); g_hbuf_rows = CH; CK(cudaMalloc(&g_hbuf, (size_t)CH * HH * 2)); }
    // Prompt chunk by chunk; the MTP head follows each chunk (row p = target state at p, token p+1),
    // so only one chunk of target states is kept whatever the prompt length.
    int x = -1;
    std::vector<int> nx(CH);
    g_pon = g_prof == 3; pmark(nullptr, st);
    for (int q0 = 0; q0 < L; q0 += CH) {
        int T = std::min(CH, L - q0);
        auto c0 = std::chrono::steady_clock::now();
        forward(m, state, ps, prompt.data() + q0, T, st);
        if (g_prof && g_prof < 3) { CK(cudaStreamSynchronize(st)); }
        auto c1 = std::chrono::steady_clock::now();
        if (q0 + T == L) {  // last chunk: the first generated token comes from the target's last row
            int row = T <= ps.logit_rows ? T - 1 : 0;
            // kept for sequences admitted next with the same prompt (clone_prompt)
            if (!g_tlog) CK(cudaMalloc(&g_tlog, (size_t)VL() * 4));
            refine(ps, row, 1, 0, st);  // lazy head: the kept row needs every logit
            CK(cudaMemcpyAsync(g_tlog, ps.logits + (size_t)row * VL(), (size_t)VL() * 4, cudaMemcpyDeviceToDevice, st));
            g_tlog_row = row; g_tlog_T = T;
            x = greedy ? next_token(ps, row, st) : sample_rows(ps, row, 1, sp, nullptr, L, st)[0].first;
        }
        CK(cudaMemcpyAsync(g_hbuf, ps.S, (size_t)T * HH * 2, cudaMemcpyDeviceToDevice, st));
        for (int i = 0; i < T; i++) nx[i] = q0 + i + 1 < L ? prompt[q0 + i + 1] : x;
        pmark("first_token", st);
        mtp_forward(m, state, ps, g_hbuf, nx.data(), q0, T, st);
        pmark("mtp_prompt", st);
        if (g_prof && g_prof < 3) {
            CK(cudaStreamSynchronize(st));
            auto c2 = std::chrono::steady_clock::now();
            fprintf(stderr, "rank %d chunk %d (%d rows): target %.1f ms, mtp %.1f ms\n", g_rank, q0, T,
                    std::chrono::duration<double, std::milli>(c1 - c0).count(), std::chrono::duration<double, std::milli>(c2 - c1).count());
        }
    }
    if (&ps != &s) {  // the draft chain continues in the decode scratch: last MTP row's state and draft logits
        CK(cudaMemcpyAsync(s.S, ps.S, HH * 2, cudaMemcpyDeviceToDevice, st));  // MTP state of the last row: row 0
        CK(cudaMemcpyAsync(s.logits, ps.logits, (size_t)VL() * 4, cudaMemcpyDeviceToDevice, st));
        s.lazy = false;  // row 0 now holds MTP draft logits, not a row of the decode scratch's last step
    }
    const bool pon = g_pon; g_pon = false;  // the chain runs captured graphs: no event records inside
    draft_chain(m, state, s, 0, L, K, d, st, &sp, qd);
    g_pon = pon; pmark("draft_chain", st);
    pdump(); g_pon = false;
    return x;
}

// A sequence whose prompt is the one prefilled just before (slot src, not stepped since): the prompt's
// caches and recurrent states are copied, the first token is drawn from the saved target logits with
// the sequence's own sampling parameters, and the MTP head reruns the last prompt row with that token.
// The target computation is the same as a prefill of its own; only draft-side work is redone.
// Prompt caches and recurrent states of a prompt of L tokens, between a slot and a set of buffers
// laid out like one slot (ldc: rows of the caches in those buffers).
struct PromptBufs { bf16* kv[NL + 1] = {}; bf16* kraw[NL + 1] = {}; bf16* kc[NL + 1] = {}; float* gdn[NL] = {}; bf16* gconv[NL] = {}; bf16* ple = nullptr; size_t ldc = 0; };
static PromptBufs slot_bufs(State& state, int slot) {
    PromptBufs b; const size_t ML = MAXLEN, kvr = (size_t)NKV() * 512, ns = (size_t)VH() * 128 * 128, nc = (size_t)3 * GCH();
    for (int l = 0; l <= NL; l++) {
        if (state.kv[l]) { b.kv[l] = state.kv[l] + slot * ML * kvr; b.kraw[l] = state.kraw[l] + slot * ML * IDX_D; b.kc[l] = state.kc[l] + slot * (ML / IDX_R) * IDX_D; }
        if (l < NL && state.gdn[l]) { b.gdn[l] = state.gdn[l] + slot * ns; b.gconv[l] = state.gconv[l] + slot * nc; }
    }
    b.ple = state.ple_hist + (size_t)slot * 9 * HH; b.ldc = ML;
    return b;
}
static void copy_prompt(const PromptBufs& dst, const PromptBufs& src, int L, cudaStream_t st) {
    const size_t kvr = (size_t)NKV() * 512, nkc = (L + IDX_R - 1) / IDX_R + 1, ns = (size_t)VH() * 128 * 128, nc = (size_t)3 * GCH();
    for (int l = 0; l <= NL; l++) {
        if (src.kv[l]) {
            CK(cudaMemcpyAsync(dst.kv[l], src.kv[l], L * kvr * 2, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(dst.kraw[l], src.kraw[l], (size_t)L * IDX_D * 2, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(dst.kc[l], src.kc[l], nkc * IDX_D * 2, cudaMemcpyDeviceToDevice, st));
        }
        if (l < NL && src.gdn[l]) {
            CK(cudaMemcpyAsync(dst.gdn[l], src.gdn[l], ns * 4, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(dst.gconv[l], src.gconv[l], nc * 2, cudaMemcpyDeviceToDevice, st));
        }
    }
    CK(cudaMemcpyAsync(dst.ple, src.ple, (size_t)9 * HH * 2, cudaMemcpyDeviceToDevice, st));
}

// Prompt cache (QE_PROMPT_CACHE entries of up to QE_PROMPT_CACHE_LEN tokens, least recently used
// replaced): the state at the end of a prefilled prompt, its last target logits row and last target
// hidden row. A later request with the same prompt tokens starts from it (clone_from) instead of
// recomputing the prompt; the computation that follows is the same as after a prefill of its own.
struct PEntry { PromptBufs b; std::vector<int> prompt; float* tlog = nullptr; bf16* hrow = nullptr; int row = 0; long used = 0; };
static std::vector<PEntry> g_pc; static long g_pc_clock = 0;
static int g_pc_n = getenv("QE_PROMPT_CACHE") ? atoi(getenv("QE_PROMPT_CACHE")) : 4;
static int g_pc_len = getenv("QE_PROMPT_CACHE_LEN") ? atoi(getenv("QE_PROMPT_CACHE_LEN")) : 4096;
static void pc_alloc(State& state) {
    if (g_pc_n <= 0 || !g_pc.empty()) return;
    const size_t P = g_pc_len, kvr = (size_t)NKV() * 512, ns = (size_t)VH() * 128 * 128, nc = (size_t)3 * GCH();
    size_t bytes = 0;
    auto al = [&](auto*& p, size_t n) { using T = std::remove_reference_t<decltype(*p)>; CK(cudaMalloc((void**)&p, n * sizeof(T))); bytes += n * sizeof(T); };
    g_pc.resize(g_pc_n);
    for (auto& e : g_pc) {
        for (int l = 0; l <= NL; l++) {
            if (state.kv[l]) { al(e.b.kv[l], P * kvr); al(e.b.kraw[l], P * IDX_D); al(e.b.kc[l], (P / IDX_R + 2) * IDX_D); }
            if (l < NL && state.gdn[l]) { al(e.b.gdn[l], ns); al(e.b.gconv[l], nc); }
        }
        al(e.b.ple, (size_t)9 * HH); al(e.tlog, (size_t)VL()); al(e.hrow, (size_t)HH);
        e.b.ldc = P;
    }
    fprintf(stderr, "rank %d: prompt cache %d entries of up to %d tokens (%.2f GB)\n", g_rank, g_pc_n, g_pc_len, bytes / 1e9);
}
static PEntry* pc_find(const std::vector<int>& prompt) {
    for (auto& e : g_pc) if (e.used && e.prompt == prompt) { e.used = ++g_pc_clock; return &e; }
    return nullptr;
}
// After a prefill (slot `slot`, before any step): keep its prompt state.
static void pc_store(State& state, int slot, const std::vector<int>& prompt, cudaStream_t st) {
    if (g_pc.empty() || (int)prompt.size() > g_pc_len || pc_find(prompt)) return;
    PEntry* v = &g_pc[0];
    for (auto& e : g_pc) if (e.used < v->used) v = &e;
    copy_prompt(v->b, slot_bufs(state, slot), (int)prompt.size(), st);
    CK(cudaMemcpyAsync(v->tlog, g_tlog, (size_t)VL() * 4, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(v->hrow, g_hbuf + (size_t)(g_tlog_T - 1) * HH, HH * 2, cudaMemcpyDeviceToDevice, st));
    v->row = g_tlog_row; v->prompt = prompt; v->used = ++g_pc_clock;
}

// Start of a sequence from a prompt state copied in: first token from the saved target logits with the
// sequence's own sampling parameters, then the MTP head on the last prompt row with that token.
static int clone_from(const Model& m, State& state, Scratch& s, const std::vector<int>& prompt, int K, const SampleParams& sp,
                      std::vector<int>& d, const float* tlog, int row, const bf16* hrow, cudaStream_t st, std::vector<QD>* qd = nullptr) {
    const int L = (int)prompt.size();
    Scratch& ps = g_pf ? *g_pf : s;
    CK(cudaMemcpyAsync(ps.logits + (size_t)row * VL(), tlog, (size_t)VL() * 4, cudaMemcpyDeviceToDevice, st));
    ps.lazy = false;  // a saved full row, not a row of the last step
    const int x = sp.temperature <= 0.f ? next_token(ps, row, st) : sample_rows(ps, row, 1, sp, nullptr, L, st)[0].first;
    mtp_forward(m, state, ps, hrow, &x, L - 1, 1, st);
    if (&ps != &s) {
        CK(cudaMemcpyAsync(s.S, ps.S, HH * 2, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(s.logits, ps.logits, (size_t)VL() * 4, cudaMemcpyDeviceToDevice, st));
        s.lazy = false;  // row 0 now holds MTP draft logits, not a row of the decode scratch's last step
    }
    draft_chain(m, state, s, 0, L, K, d, st, &sp, qd);
    return x;
}
static int clone_prompt(const Model& m, State& state, Scratch& s, int src, const std::vector<int>& prompt, int K,
                        const SampleParams& sp, std::vector<int>& d, cudaStream_t st, std::vector<QD>* qd = nullptr) {
    const int dst = state.cur, L = (int)prompt.size();
    // The source must be another slot that still holds exactly this prompt's prefill (its token list is the
    // prompt: not stepped, not reused). Otherwise the copy would be a slot onto itself, zeroed by the reset
    // below, or another prompt's state.
    if (src < 0 || src >= NSLOT || src == dst || state.tokens[src] != prompt) {
        fprintf(stderr, "rank %d: FATAL: clone_prompt from slot %d to slot %d: the source %s\n", g_rank, src, dst,
                src == dst ? "is the destination" : "does not hold this prompt");
        fflush(stderr); _exit(1);
    }
    reset_state(state);
    copy_prompt(slot_bufs(state, dst), slot_bufs(state, src), L, st);
    state.tokens[dst] = state.tokens[src];
    return clone_from(m, state, s, prompt, K, sp, d, g_tlog, g_tlog_row, g_hbuf + (size_t)(g_tlog_T - 1) * HH, st, qd);
}
static int cached_prompt(const Model& m, State& state, Scratch& s, PEntry& e, const std::vector<int>& prompt, int K,
                         const SampleParams& sp, std::vector<int>& d, cudaStream_t st, std::vector<QD>* qd = nullptr) {
    reset_state(state);
    copy_prompt(slot_bufs(state, state.cur), e.b, (int)prompt.size(), st);
    state.tokens[state.cur] = prompt;
    return clone_from(m, state, s, prompt, K, sp, d, e.tlog, e.row, e.hrow, st, qd);
}

// emit(tokens, n) after each step; stop() is polled once per step (rank 0 decides).
static std::vector<int> generate_spec(const Model& m, State& state, Scratch& s, const std::vector<int>& prompt, int N, int K,
                                      cudaStream_t st, GenStats& gs, const std::function<void(const int*, int)>& emit,
                                      const std::function<bool()>& stop, std::string* reason = nullptr,
                                      SampleParams sp = {0.f, 0, 1.f, 0}) {
    const bool greedy = sp.temperature <= 0.f;
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    auto p0t = now();
    const int L = (int)prompt.size();
    DraftRate rate;
    std::vector<int> d; std::vector<QD> qd; int x = prefill_prompt(m, state, s, prompt, rate.best(K), sp, d, st, &qd);
    std::vector<int> out{x};
    gs.prefill_ms = ms(p0t, now());
    emit(&x, 1);
    std::string why = x == EOS ? "stop" : "length";
    auto g0 = now();
    while ((int)out.size() < N && x != EOS) {
        if (agree(stop(), st, sched_sum(2166136261u, state.cur, x, d))) { why = "cancel"; break; }
        int P = (int)state.tokens[state.cur].size();
        if (P + K + 1 > MAXLEN) { why = "length"; break; }
        std::vector<int> in{x}; in.insert(in.end(), d.begin(), d.end());
        const int Kc = (int)d.size(), T = Kc + 1;
        auto c0 = now();
        forward(m, state, s, in.data(), T, st);
        std::vector<int> g;
        int a = 0;
        if (greedy) {
            g = next_tokens(s, 0, T, st);
            while (a < Kc && d[a] == g[a]) a++;
            gs.first_argmax += a > 0;
        } else {  // speculative sampling: accept each draft with probability p(draft), else resample
            std::vector<int> dr(d.begin(), d.end()); dr.push_back(-1);
            std::vector<QD> qr(T); for (int i = 0; i < Kc && i < (int)qd.size(); i++) qr[i] = qd[i];
            auto r = sample_rows(s, 0, T, sp, dr.data(), P + 1, st, qr.data());
            while (a < Kc && r[a].second) a++;
            g.assign(d.begin(), d.begin() + a); g.push_back(r[a].first);
            g.resize(T, 0);
            if (Kc > 0) gs.first_argmax += r[0].first == (!qd.empty() && qd[0].alt >= 0 ? qd[0].alt : d[0]);
        }
        auto c1 = now(); gs.tv += ms(c0, c1);
        gs.steps++; gs.accepted += a; gs.first += a > 0; gs.drafted += Kc;
        int n0 = (int)out.size();
        for (int i = 0; i <= a && (int)out.size() < N; i++) { out.push_back(g[i]); if (g[i] == EOS) break; }
        emit(out.data() + n0, (int)out.size() - n0);
        commit(state, a, T, st);
        x = g[a];
        if (out.back() == EOS) { why = "stop"; break; }
        if ((int)out.size() >= N) { why = "length"; break; }
        // MTP over the accepted rows: (target state at P+i, token g[i]), then chain the drafts
        auto c2 = now();
        mtp_forward(m, state, s, s.S, g.data(), P, a + 1, st);
        CK(cudaStreamSynchronize(st));
        auto c3 = now(); gs.tm += ms(c2, c3);
        rate.update(a, Kc);
        draft_chain(m, state, s, 0, P + a + 1, rate.best(K), d, st, &sp, &qd);
        gs.tc += ms(c3, now());
    }
    gs.decode_ms = ms(g0, now());
    if (g_prof >= 2) { fprintf(stderr, "rank %d decode profile (graphs off, synchronised):\n", g_rank); pdump(); }
    if (reason) *reason = why;
    return out;
}

// ---------------------------------------------------------------------------------------------
// Line I/O on file descriptors (poll-friendly, no iostream buffering)
// ---------------------------------------------------------------------------------------------
struct LineReader {
    int fd; std::string buf; bool eof = false;
    // next complete line; wait_ms < 0 blocks. Returns false if none is available (or at EOF).
    bool next(std::string& line, int wait_ms) {
        for (;;) {
            size_t nl = buf.find('\n');
            if (nl != std::string::npos) { line = buf.substr(0, nl); buf.erase(0, nl + 1); return true; }
            if (eof) return false;
            pollfd p{fd, POLLIN, 0};
            int r = poll(&p, 1, wait_ms);
            if (r <= 0) return false;
            char tmp[65536];
            ssize_t n = read(fd, tmp, sizeof(tmp));
            if (n <= 0) { eof = true; if (!buf.empty()) { line = buf; buf.clear(); return true; } return false; }
            buf.append(tmp, n);
            wait_ms = wait_ms < 0 ? -1 : 0;
        }
    }
};
static void write_all(int fd, const std::string& s) {
    size_t o = 0;
    while (o < s.size()) { ssize_t n = write(fd, s.data() + o, s.size() - o); if (n <= 0) { perror("write"); exit(1); } o += n; }
}

// Control connection between rank 0 (listens) and the other rank (connects). It carries the NCCL id
// at start-up, then the GEN lines. Each node can thus run as an independent service: rank 1 waits
// for rank 0 (and exits when rank 0 goes away, to be restarted by its supervisor).
static int g_ctrl = -1;
static std::atomic<bool> g_wd_stop{false};  // set when this rank shuts down in order (watchdog.cuh)
static int control_connect() {
    const char* host = getenv("QE_CTRL_HOST");
    int port = getenv("QE_CTRL_PORT") ? atoi(getenv("QE_CTRL_PORT")) : 18600;
    int one = 1;
    if (g_rank == 0) {
        int ls = socket(AF_INET, SOCK_STREAM, 0);
        setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(port);
        a.sin_addr.s_addr = host ? inet_addr(host) : htonl(INADDR_ANY);
        if (bind(ls, (sockaddr*)&a, sizeof(a)) || listen(ls, 1)) { perror("control listen"); exit(1); }
        int c = accept(ls, nullptr, nullptr);
        if (c < 0) { perror("control accept"); exit(1); }
        close(ls);
        setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        return c;
    }
    if (!host) { fprintf(stderr, "QE_CTRL_HOST must name rank 0's address\n"); exit(1); }
    for (int i = 0;; i++) {
        int c = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(port); a.sin_addr.s_addr = inet_addr(host);
        if (connect(c, (sockaddr*)&a, sizeof(a)) == 0) { setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)); return c; }
        close(c);
        if (i % 150 == 0) fprintf(stderr, "rank %d: waiting for rank 0 at %s:%d\n", g_rank, host, port);
        usleep(200000);
    }
}
static void read_exact(int fd, void* p, size_t n) {
    char* c = (char*)p;
    while (n) { ssize_t r = read(fd, c, n); if (r <= 0) { fprintf(stderr, "control connection closed\n"); exit(1); } c += r; n -= r; }
}

// ---------------------------------------------------------------------------------------------
// Several sequences decoded together (QE_SLOTS > 1). Each step verifies the drafts of every running
// sequence in one target pass (one segment per sequence, its own state slot), then runs the MTP head
// for all of them. Row results do not depend on the other rows of a step, so each sequence gets
// exactly the tokens it would get alone. A new request's prompt runs between two steps.
// Rank 0 sends the other rank, before every step, the requests admitted and cancelled:
//   STEP <n_admitted> <n_cancelled> <eof> <schedule checksum> <lag>, then the n_admitted GEN lines and the n_cancelled ids.
// ---------------------------------------------------------------------------------------------
#ifdef QE_KT
// QE_KT_SERVE=1 (diagnosis build): per phase of a served step, host wall time against the device's own
// timestamps (span from the first kernel's start to the last kernel's end, and the sum of kernel durations).
// Phases: target step + selection by rows, first MTP pass + draft, one chain link, host time between steps.
static int g_kt_serve = getenv("QE_KT_SERVE") ? atoi(getenv("QE_KT_SERVE")) : 0;
struct KtAcc { double wall = 0, span = 0, dur = 0, lead = 0; long n = 0, k = 0; };
static KtAcc g_kta[12];  // 0..8: target step of r rows, 9: first MTP pass, 10: chain link, 11: between steps
static std::chrono::steady_clock::time_point g_kt_t0, g_kt_last; static bool g_kt_have = false; static long g_kt_steps = 0;
static void kt_begin() {
    if (!g_kt_serve) return;
    const unsigned z = 1; static bool on = false;
    if (!on) { CK(cudaMemcpyToSymbol(kt_on, &z, 4)); on = true; }
    const unsigned zero = 0; CK(cudaMemcpyToSymbol(kt_n, &zero, 4));
    g_kt_t0 = std::chrono::steady_clock::now();
}
static void kt_end(int c) {  // the stream must be idle (called after a synchronising selection)
    if (!g_kt_serve) return;
    const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g_kt_t0).count();
    static std::vector<unsigned long long> ts(2 * KT_MAX);
    unsigned n = 0; CK(cudaMemcpyFromSymbol(&n, kt_n, 4)); n = std::min(n, KT_MAX);
    if (!n) return;
    CK(cudaMemcpyFromSymbol(ts.data(), kt_ts, (size_t)n * 16));
    double d = 0; for (unsigned i = 0; i < n; i++) d += (double)(ts[2 * i + 1] - ts[2 * i]);
    KtAcc& a = g_kta[c]; a.wall += wall; a.span += (ts[2 * n - 1] - ts[0]) / 1e6; a.dur += d / 1e6; a.n++; a.k += n;
}
static void kt_between() {
    if (!g_kt_serve) return;
    auto t = std::chrono::steady_clock::now();
    if (g_kt_have) { g_kta[11].wall += std::chrono::duration<double, std::milli>(t - g_kt_last).count(); g_kta[11].n++; }
    if (++g_kt_steps % 200 == 0)
        for (int c = 0; c < 12; c++) { const KtAcc& a = g_kta[c]; if (!a.n) continue;
            fprintf(stderr, "rank %d kt %s%d: n %ld, wall %.3f ms, device span %.3f, kernel time %.3f, kernels %.0f\n", g_rank,
                    c < 9 ? "target rows " : c == 9 ? "first mtp " : c == 10 ? "chain link " : "between ", c, a.n, a.wall / a.n, a.span / a.n, a.dur / a.n, (double)a.k / a.n); }
}
static void kt_mark_end() { if (g_kt_serve) { g_kt_last = std::chrono::steady_clock::now(); g_kt_have = true; } }
#define KTS_BEGIN() kt_begin()
#define KTS_END(c) kt_end(c)
#define KTS_BETWEEN() kt_between()
#define KTS_MARK() kt_mark_end()
#else
#define KTS_BEGIN() ((void)0)
#define KTS_END(c) ((void)0)
#define KTS_BETWEEN() ((void)0)
#define KTS_MARK() ((void)0)
#endif
static int g_batch_rows = getenv("QE_BATCH_ROWS") ? atoi(getenv("QE_BATCH_ROWS")) : 8;  // rows per shared step
// Confidence gate of the draft chains (see serve_batched). File scope: the start-up handshake compares
// the effective values between the ranks.
static const int gate_mode = getenv("QE_PREFIX_GATE") ? atoi(getenv("QE_PREFIX_GATE")) : 2;  // default: expected-gain chain
static const float gate_cont = getenv("QE_GATE_CONT") ? (float)atof(getenv("QE_GATE_CONT")) : 0.4f;
static const float gate_keep = getenv("QE_GATE_KEEP") ? (float)atof(getenv("QE_GATE_KEEP")) : 0.25f;
static const int gate_kmax = std::max(1, std::min({SNAPS, MAXT - 1, getenv("QE_GATE_KMAX") ? atoi(getenv("QE_GATE_KMAX")) : SNAPS}));
static const bool gate_sampled = getenv("QE_GATE_SAMPLED") && atoi(getenv("QE_GATE_SAMPLED")) == 1;

// Prompt-lookup (n-gram) drafts, QE_NGRAM=1 (off by default). One active sequence, deterministic drafts only.
// After the first MTP pass of a step, the longest suffix of the sequence (prompt + generated tokens, at most
// QE_NGRAM_MAXM tokens, at least QE_NGRAM_MIN) that occurred earlier in the last QE_NGRAM_WIN tokens gives a
// candidate continuation (the tokens that followed its most recent occurrence). It replaces the MTP chain when
// its first token is the MTP head's own first draft and its expected gain is higher: the continuation length L
// (2 .. QE_NGRAM_K) maximises (1 - b^(L+1)) / (1 - b) / (C0 + C1 L), b the sequence's acceptance rate of its
// n-gram drafts, against the same expression for the MTP chain (its own rate, row + link cost); C0, C1 from
// QE_NGRAM_COST (ms, default 16.5,2.15; link 1.04). The candidates are ordinary deterministic drafts checked by
// the same verification: a greedy row keeps a draft only if it is the argmax, and a sampled row's token does not
// depend on its draft (sampling.cuh), so outputs are the same with and without QE_NGRAM; only speed changes.
// Every input of the decision (tokens, accepted counts, MTP draft) is the same on every rank.
static const int g_ngram = getenv("QE_NGRAM") ? atoi(getenv("QE_NGRAM")) : 0;
static const int g_ng_min = std::max(1, getenv("QE_NGRAM_MIN") ? atoi(getenv("QE_NGRAM_MIN")) : 3);
static const int g_ng_maxm = std::max(g_ng_min, getenv("QE_NGRAM_MAXM") ? atoi(getenv("QE_NGRAM_MAXM")) : 16);
static const int g_ng_k = std::max(2, std::min({SNAPS, MAXT - 1, getenv("QE_NGRAM_K") ? atoi(getenv("QE_NGRAM_K")) : SNAPS}));
static const int g_ng_win = std::max(16, getenv("QE_NGRAM_WIN") ? atoi(getenv("QE_NGRAM_WIN")) : 16384);
static double g_ng_c0 = 16.5, g_ng_c1 = 2.15, g_ng_link = 1.04;
static bool ng_cost_init = [] { if (getenv("QE_NGRAM_COST")) sscanf(getenv("QE_NGRAM_COST"), "%lf,%lf,%lf", &g_ng_c0, &g_ng_c1, &g_ng_link); return true; }();
struct NgRate {  // acceptance of a sequence's n-gram drafts (geometric model, as DraftRate)
    double acc = 0.8, att = 1.0;
    void update(int accepted, int drafted) { int tried = accepted + (accepted < drafted ? 1 : 0); acc = 0.9 * acc + accepted; att = 0.9 * att + tried; }
};
// expected tokens per ms of a k-draft step with per-draft acceptance a and cost c0 + c1 k; best k in [kmin, kmax]
static double ng_gain(double a, int k, double c0, double c1) { a = std::min(0.999, std::max(0.0, a)); return (1 - std::pow(a, k + 1)) / (1 - a) / (c0 + c1 * k); }
static int ng_best(double a, int kmin, int kmax, double c0, double c1, double& e) {
    int bk = kmin; e = -1;
    for (int k = kmin; k <= kmax; k++) { const double v = ng_gain(a, k, c0, c1); if (v > e) { e = v; bk = k; } }
    return bk;
}
// Longest suffix match of h + [x] (length >= g_ng_min, most recent occurrence first among equal lengths); out = up to
// kmax tokens that followed it. Returns the match length (0: none).
static int ngram_lookup(const std::vector<int>& h, int x, int kmax, std::vector<int>& out) {
    const int n = (int)h.size() + 1;
    auto at = [&](int i) { return i == n - 1 ? x : h[i]; };
    int best = 0, bj = -1;
    for (int j = n - 2, lo = std::max(0, n - 1 - g_ng_win); j >= lo; j--) {
        if (h[j] != x) continue;
        int l = 1;
        while (l < g_ng_maxm && j - l >= 0 && h[j - l] == at(n - 1 - l)) l++;
        if (l > best) { best = l; bj = j; if (l >= g_ng_maxm) break; }
    }
    out.clear();
    if (best < g_ng_min) return 0;
    for (int i = bj + 1; i < n && (int)out.size() < kmax; i++) out.push_back(at(i));
    return best;
}

struct Seq {
    std::string id; int slot = 0, K = 1; long max_new = 0; SampleParams sp{};
    std::vector<int> prompt, out, d; int x = -1;
    std::vector<QD> qd;  // q of each draft in d (n = 0: deterministic draft)
    GenStats gs; std::chrono::steady_clock::time_point t_dec; std::string why;
    int r0 = 0, n = 0, P = 0, a = 0, mrow = 0, Kn = 1; std::vector<int> g;  // per-step bookkeeping
    float pre = 1.f;  // QE_ALLOC=2: predicted acceptance of the draft chain so far
    DraftRate rate;
    NgRate ngr; bool ng = false;  // QE_NGRAM: rate of the n-gram drafts; the drafts of the current step are n-gram drafts
};

// confident_draft for the draft rows 0..n-1 of a shared step in one launch and one exchange: argmax as
// k_argmax_local (same values, same tie breaking), then the row's mass relative to its maximum at
// inv_t[row]; out[3 * row] = {max, global index, mass}.
__global__ void k_argmax_mass(const float* __restrict__ logits, int VLn, int base, float* out, const float* __restrict__ inv_t) {
    __shared__ float sv[1024]; __shared__ int si[1024];
    logits += (size_t)blockIdx.x * VLn; out += 3 * blockIdx.x;
    float b = -INFINITY; int bi = 0;
    for (int i = threadIdx.x; i < VLn; i += blockDim.x) { float v = rb(logits[i]); if (v > b) { b = v; bi = i; } }
    sv[threadIdx.x] = b; si[threadIdx.x] = bi;
    __syncthreads();
    for (int o = blockDim.x / 2; o; o >>= 1) {
        if (threadIdx.x < o) { float v = sv[threadIdx.x + o]; int i = si[threadIdx.x + o];
            if (v > sv[threadIdx.x] || (v == sv[threadIdx.x] && i < si[threadIdx.x])) { sv[threadIdx.x] = v; si[threadIdx.x] = i; } }
        __syncthreads();
    }
    const float mx = sv[0]; const int mi = si[0]; const float it = inv_t[blockIdx.x];
    __syncthreads();
    float sum = 0.f;
    for (int i = threadIdx.x; i < VLn; i += blockDim.x) sum += __expf((rb(logits[i]) - mx) * it);
    sv[threadIdx.x] = sum;
    __syncthreads();
    for (int o = blockDim.x / 2; o; o >>= 1) {
        if (threadIdx.x < o) sv[threadIdx.x] += sv[threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x == 0) { out[0] = mx; out[1] = (float)(mi + base); out[2] = sv[0]; }
}
static std::vector<int> confident_drafts(Scratch& s, int n, const float* inv_t, float* confidence, cudaStream_t st) {
    static float* d_it = nullptr;
    if (!d_it) CK(cudaMalloc(&d_it, DMAX * 4));
    refine(s, 0, n, 1, st);
    CK(cudaMemcpyAsync(d_it, inv_t, n * 4, cudaMemcpyHostToDevice, st));
    k_argmax_mass<<<n, 1024, 0, st>>>(s.logits, VL(), g_rank * VL(), s.amax, d_it);
    if (g_world > 1) NC(ncclAllGather(s.amax, s.gmax, 3 * n, ncclFloat, g_comm, st));
    float h[3 * DMAX * 8];
    CK(cudaMemcpyAsync(h, g_world > 1 ? s.gmax : s.amax, 3 * sizeof(float) * n * g_world, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    std::vector<int> out(n);
    for (int t = 0; t < n; t++) {
        int best = 3 * t;
        for (int r = 1; r < g_world; r++) {
            const int i = 3 * (r * n + t);
            if (h[i] > h[best] || (h[i] == h[best] && h[i + 1] < h[best + 1])) best = i;
        }
        double mass = 0;
        for (int r = 0; r < g_world; r++) { const int i = 3 * (r * n + t); mass += h[i + 2] * std::exp((double(h[i]) - h[best]) * inv_t[t]); }
        confidence[t] = mass >= 1 ? float(1 / mass) : 0.f;
        out[t] = int(h[best + 1]);
    }
    return out;
}

// Batch-aware draft allocation (QE_ALLOC, default 2 = the confidence gate below; 0 = the fixed split of
// QE_BATCH_ROWS above; 1 = by acceptance history).
// QE_ALLOC=1: after a shared step, the next step's drafts are given to the sequences by greedy marginal gain: every
// sequence starts at 1 draft, then one more draft row goes, repeatedly, to the sequence whose next draft
// has the largest expected yield alpha_i^(k_i+1) (alpha_i = its own acceptance rate, DraftRate); of that
// greedy path the prefix kept is the one maximising
//     (expected tokens of the step, sum_i (1 - alpha_i^(k_i+1)) / (1 - alpha_i)) / (cost of the step).
// Step cost (ms) = piecewise-linear in the step's rows (QE_STEP_COST="rows:ms,rows:ms,...", ends extrapolated)
//                  + QE_CHAIN_COST per draft-chain level (max_i k_i - 1 extra MTP passes).
// Bounds: k_i <= the request's K, SNAPS and MAXT - 1; rows of the step <= QE_ALLOC_ROWS (default 16, the
// widest step the fused kernels and the RDMA exchange serve) and DMAX.
// QE_ROWSTAT=n prints every n shared steps the measured cost by row count, in QE_STEP_COST form (recalibration).
// The choice is a function of the sequences' acceptance histories only (same on both ranks). Drafts only
// change speed: greedy output is unchanged; a seeded sampled sequence's draws depend on its draft counts,
// hence on the sequences sharing its steps (as they already did through the fixed split).
// QE_ALLOC=2 (confidence gate for shared steps, as QE_PREFIX_GATE=2 does for one sequence): every sequence's
// draft chain goes on while the product of the draft head's own probabilities of its argmax drafts, at the
// request's temperature, stays >= QE_BGATE_CONT, and a draft whose product is under QE_BGATE_KEEP is not
// verified; QE_ALLOC_ROWS bounds the step (the most confident chains go on first). Argmax drafts only: with
// QE_SAMPLED_DRAFTS the history allocation above is used.
// Defaults measured 13/12/2026, 4 sequences with distinct prompts, against the fixed split of 8 rows (tok/s, all
// sequences together): 24 mixed prompts 4 at a time 186 against 174 greedy and 175 against 170 at T=0.6, 2 at a
// time 142 against 132 and 138 against 130; 4 prose prompts at T=0.6 165 against 169 (the one case measured
// slower). Lower thresholds lose more at T=0.6 on prose (0.6/0.45: 148 against 168, 0.7/0.55: 158).
static int g_alloc = getenv("QE_ALLOC") ? atoi(getenv("QE_ALLOC")) : 2;
static float g_bg_cont = getenv("QE_BGATE_CONT") ? (float)atof(getenv("QE_BGATE_CONT")) : 0.8f;
static float g_bg_keep = getenv("QE_BGATE_KEEP") ? (float)atof(getenv("QE_BGATE_KEEP")) : 0.65f;
static int g_alloc_rows = getenv("QE_ALLOC_ROWS") ? atoi(getenv("QE_ALLOC_ROWS")) : 16;
static double g_chain_cost = getenv("QE_CHAIN_COST") ? atof(getenv("QE_CHAIN_COST")) : 1.5;
static int g_rowstat = getenv("QE_ROWSTAT") ? atoi(getenv("QE_ROWSTAT")) : 0;
struct StepCost {
    std::vector<std::pair<double, double>> p;  // (rows, ms), increasing rows
    StepCost() {
        const char* e = getenv("QE_STEP_COST");
        std::stringstream ss(e ? e : "4:23.0,8:32.6,12:45.1,16:51.3"); std::string x;
        while (std::getline(ss, x, ',')) { double r, c; if (sscanf(x.c_str(), "%lf:%lf", &r, &c) == 2 && c > 0 && (p.empty() || r > p.back().first)) p.push_back({r, c}); }
        if (p.empty()) p = {{8, 32.6}, {16, 51.3}};
    }
    double at(int rows) const {
        if (p.size() == 1) return p[0].second * std::max(1, rows) / p[0].first;
        size_t i = 1; while (i + 1 < p.size() && rows > p[i].first) i++;
        const double c = p[i - 1].second + (p[i].second - p[i - 1].second) * (rows - p[i - 1].first) / (p[i].first - p[i - 1].first);
        return std::max(1.0, c);
    }
};
static void alloc_drafts(std::vector<Seq>& run) {
    static const StepCost sc;
    const int n = (int)run.size();
    if (n < 2 || n > BMAX) return;
    int k[BMAX], cap[BMAX], bk[BMAX]; double a[BMAX], nxt[BMAX];
    int rows = 0, kmax = 1; double E = 0;
    for (int i = 0; i < n; i++) {
        a[i] = std::min(0.999, std::max(0.0, run[i].rate.acc / run[i].rate.att));
        cap[i] = std::max(1, std::min({run[i].K, SNAPS, MAXT - 1}));
        k[i] = bk[i] = 1; E += 1 + a[i]; nxt[i] = a[i] * a[i]; rows += 2;
    }
    const int maxrows = std::min(g_alloc_rows, DMAX);
    double best = E / (sc.at(rows) + g_chain_cost * (kmax - 1));
    while (rows < maxrows) {
        int j = -1;
        for (int i = 0; i < n; i++) if (k[i] < cap[i] && (j < 0 || nxt[i] > nxt[j])) j = i;  // ties: first sequence
        if (j < 0) break;
        k[j]++; E += nxt[j]; nxt[j] *= a[j]; rows++; kmax = std::max(kmax, k[j]);
        const double v = E / (sc.at(rows) + g_chain_cost * (kmax - 1));
        if (v > best) { best = v; for (int i = 0; i < n; i++) bk[i] = k[i]; }
    }
    for (int i = 0; i < n; i++) run[i].Kn = bk[i];
}

static bool parse_gen(const std::string& line, Seq& q, std::string& err) {
    std::istringstream is(line); std::string cmd; long n = 0, K = 0;
    is >> cmd >> q.id >> q.max_new >> K >> q.sp.temperature >> q.sp.top_k >> q.sp.top_p >> q.sp.seed >> n;
    q.K = (int)K;
    for (long i = 0; i < n; i++) { long t; if (!(is >> t)) break; q.prompt.push_back((int)t); }
    if (n < 1 || (long)q.prompt.size() != n) err = "bad prompt";
    else if (K < 1 || K + 1 > MAXT) err = "K must be 1.." + std::to_string(MAXT - 1);
    else if (q.max_new < 1) err = "max_new must be >= 1";
    else if (!(q.sp.temperature >= 0.f) || !(q.sp.top_p > 0.f && q.sp.top_p <= 1.f)) err = "bad sampling parameters";
    else if (n + q.max_new + MAXT > MAXLEN) err = "context " + std::to_string(n) + " + " + std::to_string(q.max_new) + " exceeds " + std::to_string(MAXLEN);
    else for (int t : q.prompt) if (t < 0 || t >= VOCAB) { err = "token id out of range"; break; }
    return err.empty();
}

// Start-up: both ranks wait for each other, then run one untimed prompt through every prefill path
// (a full chunk, a tail chunk, the MTP head, the first drafts) before rank 0 reports READY. Without it the
// first requests after a start wait for the slower rank to finish setting up (rank 1 allocates its state
// later: tens of seconds) and pay first-use costs. The slot is reset afterwards; nothing it computes is
// kept (prompt cache, clone source and statistics are not touched), so outputs are unchanged.
// QE_WARMUP=0 turns it off (both ranks must agree: the setting is in the handshake hash).
static void barrier(cudaStream_t st) {  // returns on both ranks once both have called it (a broadcast root need not wait)
    if (g_world == 1) return;
    if (!g_flag_dev) CK(cudaMalloc(&g_flag_dev, 8));
    NC(ncclAllReduce(g_flag_dev, g_flag_dev, 1, ncclInt, ncclSum, g_comm, st));
    CK(cudaStreamSynchronize(st));
}
static void warm_up(const Model& m, State& state, Scratch& s, cudaStream_t st) {
    auto t0 = std::chrono::steady_clock::now();
    barrier(st);  // the peer is set up too
    auto t1 = std::chrono::steady_clock::now();
    const bool on = !getenv("QE_WARMUP") || atoi(getenv("QE_WARMUP")) != 0;
    if (on) {
        const int CH = g_pf ? g_pf->T : s.T;
        const int L = std::min(CH + CH / 2 + 7, MAXLEN - 2 * MAXT);  // a full chunk and a tail
        std::vector<int> prompt(L);
        for (int i = 0; i < L; i++) prompt[i] = 1000 + (int)((i * 7919LL) % 50000);
        std::vector<int> d; std::vector<QD> qd;
        state.cur = 0;
        prefill_prompt(m, state, s, prompt, std::min(4, MAXT - 1), SampleParams{0.f, 0, 1.f, 0}, d, st, &qd);
        CK(cudaStreamSynchronize(st));
        reset_slot(state, 0);
        barrier(st);
    }
    auto t2 = std::chrono::steady_clock::now();
    fprintf(stderr, "rank %d: start-up wait for the peer %.1f s, warm-up %.1f s\n", g_rank,
            std::chrono::duration<double>(t1 - t0).count(), std::chrono::duration<double>(t2 - t1).count());
}

static int serve_batched(const Model& m, Scratch& s, cudaStream_t st) {
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    State state = make_state();
    pc_alloc(state);
    warm_up(m, state, s, st);
    const int ctrl = g_ctrl;
    LineReader in{g_rank == 0 ? 0 : ctrl};
    if (g_rank == 0) { printf("READY %d %d\n", MAXLEN, NSLOT); fflush(stdout); }
    fprintf(stderr, "rank %d: serving %d sequences together (context %d tokens each)\n", g_rank, NSLOT, MAXLEN);
    std::vector<int> free_slots; for (int i = NSLOT - 1; i >= 0; i--) free_slots.push_back(i);
    std::vector<Seq> run;                 // running sequences
    std::vector<std::string> queue;       // rank 0: validated GEN lines waiting for a slot
    std::vector<std::string> cancels;     // rank 0: ids to cancel at the next step
    auto out_line = [&](const std::string& l) { if (g_rank == 0) write_all(1, l + "\n"); };
    auto emit = [&](Seq& q, const int* t, int k) {
        if (g_rank != 0 || k <= 0) return;
        std::string o = "TOK " + q.id;
        for (int i = 0; i < k; i++) o += " " + std::to_string(t[i]);
        out_line(o);
    };
    // Slot whose prompt was prefilled last in the current admission round (-1: none): its state can be
    // copied by a following request with the same prompt (clone_prompt). It stops being a valid source
    // as soon as its sequence ends: the slot goes back to the free list and the next admission of the
    // same round takes it (LIFO), so the copy would be a slot onto itself or, after a prompt-cache hit
    // took the slot, another prompt's state.
    int share_slot = -1;
    auto finish = [&](size_t i) {
        Seq& q = run[i];
        if (q.slot == share_slot) share_slot = -1;
        q.gs.decode_ms = ms(q.t_dec, now());
        char b[256]; snprintf(b, sizeof b, "END %s %s %zu %zu %.1f %.1f", q.id.c_str(), q.why.c_str(), q.out.size(), q.prompt.size(), q.gs.prefill_ms, q.gs.decode_ms);
        out_line(b);
        draft_stats(q.id, q.gs, q.out.size(), q.sp.temperature);
        free_slots.push_back(q.slot);
        run.erase(run.begin() + i);
    };
    bool eof = false;
    // Rank 0: read the requests, decide a step's admissions and cancels, and send them to the other rank.
    // QE_STEP_AHEAD=1 (rank 0, default; 0: off): the control line of the NEXT step is decided and sent right after the current
    // target step is enqueued, so it reaches the other rank while both compute. Otherwise that rank starts
    // every step later than rank 0 by the control line's delivery (measured 0.45 ms per step, 13/12/2026) and
    // rank 0 waits for it in the step's first collective. Admissions and cancels arriving during a step take
    // effect one step later; the tokens generated are unchanged.
    // Schedule checksum (chk, see sched_sum): a line decided at the top of step n carries the checksum of
    // what step n is about to run (lag 0); a line decided ahead, during step n for step n + 1, carries step
    // n's (lag 1), since step n + 1's is not known yet. The other rank compares it with its own checksum of
    // that step, so with QE_STEP_AHEAD a divergence is detected one step later.
    // QE_STEP_AHEAD is read by rank 0 only (the lag field tells the other rank): it may differ between ranks.
    static const bool step_ahead = !getenv("QE_STEP_AHEAD") || atoi(getenv("QE_STEP_AHEAD")) == 1;  // default on
    bool pre = false; std::vector<std::string> pre_adm, pre_can;
    uint32_t prev_chk = 0;  // other rank: checksum of the previous step (lines with lag 1)
    auto decide = [&](bool idle, std::vector<std::string>& adm, std::vector<std::string>& can, uint32_t chk, int lag) {
            std::string l;
            while (!eof && in.next(l, idle ? -1 : 0)) {
                idle = false;
                std::istringstream is(l); std::string c, id; is >> c >> id;
                if (c == "PING") out_line("PONG");
                else if (c == "CANCEL") {
                    auto it = std::find_if(queue.begin(), queue.end(), [&](const std::string& g) {
                        std::istringstream gs(g); std::string a, b; gs >> a >> b; return b == id; });
                    if (it != queue.end()) { queue.erase(it); out_line("END " + id + " cancel 0 0 0.0 0.0"); }
                    else cancels.push_back(id);
                } else if (c == "GEN") {
                    Seq q; std::string err;
                    if (!parse_gen(l, q, err)) out_line("ERR " + q.id + " " + err);
                    else queue.push_back(l);
                } else out_line("ERR - unknown command");
            }
            if (in.eof) eof = true;
            while (!queue.empty() && adm.size() < free_slots.size()) { adm.push_back(queue.front()); queue.erase(queue.begin()); }
            can.swap(cancels);
            if (ctrl >= 0) {
                std::string msg = "STEP " + std::to_string(adm.size()) + " " + std::to_string(can.size()) + " " + (eof ? "1" : "0") + " " + std::to_string(chk) + " " + std::to_string(lag) + "\n";
                for (auto& a : adm) msg += a + "\n";
                for (auto& c : can) msg += c + "\n";
                write_all(ctrl, msg);
            }
    };
    for (;;) {
        // ---- rank 0: read requests (block only when idle), decide this step's admissions and cancels
        std::vector<std::string> adm, can;
        uint32_t chk = 2166136261u;  // what this rank would run next, before this step's cancels and admissions
        for (auto& q : run) chk = sched_sum(chk, q.slot, q.x, q.d);
        if (g_rank == 0 && pre) { adm.swap(pre_adm); can.swap(pre_can); pre = false; }  // decided and sent during the previous step
        else if (g_rank == 0) decide(run.empty() && queue.empty(), adm, can, chk, 0);
        else {
            std::string l;
            if (!in.next(l, -1)) break;  // rank 0 gone
            std::istringstream is(l); std::string c; size_t na = 0, nc = 0; int e = 0; uint32_t chk0 = 0; int lag = 0; is >> c >> na >> nc >> e >> chk0 >> lag;
            if (c != "STEP" || !is || (lag != 0 && lag != 1)) { fprintf(stderr, "rank %d: unexpected control line\n", g_rank); exit(1); }
            sched_check(lag ? prev_chk : chk, chk0);
            for (size_t i = 0; i < na + nc; i++) { if (!in.next(l, -1)) exit(1); (i < na ? adm : can).push_back(l); }
            eof = e != 0;
        }
        prev_chk = chk;
        // ---- cancels (and everything at EOF)
        for (size_t i = 0; i < run.size();) {
            bool c = eof || std::find(can.begin(), can.end(), run[i].id) != can.end();
            if (c) { run[i].why = "cancel"; finish(i); } else i++;
        }
        if (eof) break;
        // ---- admissions: prompt, first token, first drafts (a prompt equal to the one prefilled just
        //      before in this step is copied from that sequence's slot)
        share_slot = -1;
        for (auto& l : adm) {
            Seq q; std::string err; parse_gen(l, q, err);
            lazy_schedule(); fuse_schedule();
            q.slot = free_slots.back(); free_slots.pop_back();
            auto t0 = now();
            state.cur = q.slot;
            bool fresh = false;
            if (PEntry* e = pc_find(q.prompt))
                q.x = cached_prompt(m, state, s, *e, q.prompt, q.rate.best(q.K), q.sp, q.d, st, &q.qd);
            else if (g_share && share_slot >= 0 && share_slot != q.slot && state.tokens[share_slot] == q.prompt)
                q.x = clone_prompt(m, state, s, share_slot, q.prompt, q.rate.best(q.K), q.sp, q.d, st, &q.qd);
            else {
                q.x = prefill_prompt(m, state, s, q.prompt, q.rate.best(q.K), q.sp, q.d, st, &q.qd);
                share_slot = q.slot; fresh = true;
            }
            q.out = {q.x};
            q.gs.prefill_ms = ms(t0, now());
            q.t_dec = now();
            run.push_back(std::move(q));
            Seq& r = run.back();
            emit(r, &r.x, 1);
            if (fresh) pc_store(state, r.slot, r.prompt, st);  // after the first token is out
            r.why = r.x == EOS ? "stop" : "length";
            if (r.x == EOS || (long)r.out.size() >= r.max_new) finish(run.size() - 1);
        }
        if (run.empty()) continue;
        // ---- one target step for every running sequence: [x, drafts]
        auto ph0 = now();
        KTS_BETWEEN(); KTS_BEGIN();
        std::vector<SegIn> segs; std::vector<std::vector<int>> ins(run.size());
        int r = 0;
        for (size_t i = 0; i < run.size(); i++) {
            Seq& q = run[i];
            q.P = (int)state.tokens[q.slot].size();
            ins[i] = {q.x}; ins[i].insert(ins[i].end(), q.d.begin(), q.d.end());
            q.r0 = r; q.n = (int)ins[i].size(); r += q.n;
            segs.push_back({q.slot, ins[i].data(), q.n});
        }
        forward(m, state, s, segs, st);
        if (step_ahead && g_rank == 0 && !eof) { pre_adm.clear(); pre_can.clear(); decide(false, pre_adm, pre_can, chk, 1); pre = true; }
        if (g_prof) CK(cudaStreamSynchronize(st));  // profiling: forward GPU time ends here
        auto ph1 = now();
        bool any_greedy = false;
        for (auto& q : run) any_greedy |= q.sp.temperature <= 0.f;
        // each sequence's rows made exact for its own selection rule; neighbours with the same rule share one pass
        auto rule = [](const Seq& q) { return q.sp.temperature <= 0.f ? 1 : (q.sp.top_k > 0 ? std::min(q.sp.top_k, SAMPLE_CAND) : 0); };
        for (size_t i = 0; i < run.size();) {
            size_t j = i + 1;
            while (j < run.size() && rule(run[j]) == rule(run[i])) j++;
            refine(s, run[i].r0, run[j - 1].r0 + run[j - 1].n - run[i].r0, rule(run[i]), st);
            i = j;
        }
        std::vector<int> gt; if (any_greedy) gt = next_tokens(s, 0, r, st);
        std::vector<std::pair<int, int>> sb;
        bool any_sampled = false;
        for (auto& q : run) any_sampled |= q.sp.temperature > 0.f;
        if (any_sampled) {  // every sampled sequence of the step in one launch
            std::vector<SampleParams> rsp(r); std::vector<int> rd(r, -1), rp(r, 0); std::vector<QD> rq(r);
            for (auto& q : run) for (int i = 0; i < q.n; i++) {
                rsp[q.r0 + i] = q.sp; rp[q.r0 + i] = q.P + 1 + i;
                if (q.sp.temperature <= 0.f) rsp[q.r0 + i].temperature = 0.f;
                rd[q.r0 + i] = i < (int)q.d.size() ? q.d[i] : -1;
                if (i < (int)q.d.size() && i < (int)q.qd.size()) rq[q.r0 + i] = q.qd[i];
            }
            sb = sample_batch(s, r, rsp, rd, rp, st, rq.data(), run.size()==1);
        }
        KTS_END(std::min(r, 8));
        auto ph1n = now();
        for (auto& q : run) {
            q.a = 0; q.g.clear();
            if (q.sp.temperature <= 0.f) {
                q.g.assign(gt.begin() + q.r0, gt.begin() + q.r0 + q.n);
                while (q.a < (int)q.d.size() && q.d[q.a] == q.g[q.a]) q.a++;
                q.gs.first_argmax += q.a > 0;
            } else {
                const std::pair<int, int>* rr = sb.data() + q.r0;
                while (q.a < (int)q.d.size() && rr[q.a].second) q.a++;
                q.g.assign(q.d.begin(), q.d.begin() + q.a); q.g.push_back(rr[q.a].first);
                q.g.resize(q.n, 0);
                if (!q.d.empty()) q.gs.first_argmax += rr[0].first == (!q.qd.empty() && q.qd[0].alt >= 0 ? q.qd[0].alt : q.d[0]);
            }
            q.gs.steps++; q.gs.accepted += q.a; q.gs.first += q.a > 0; q.gs.drafted += (long)q.d.size();
            if (g_prof && r >= g_prof_rows) { g_acc += q.a; g_dr += (int)q.d.size(); g_tok += q.a + 1; g_nsq++; }
            if (q.ng) { q.ngr.update(q.a, (int)q.d.size()); q.gs.ng_steps++; q.gs.ng_drafted += (long)q.d.size(); q.gs.ng_accepted += q.a; }
            else q.rate.update(q.a, (int)q.d.size());
            q.ng = false;
            // several sequences share the step: an extra draft row costs every sequence time, so drafts
            // are bounded by a row budget for the whole step (QE_BATCH_ROWS)
            q.Kn = run.size() > 1 ? std::max(1, std::min(q.rate.best(q.K), g_batch_rows / (int)run.size() - 1)) : q.rate.best(q.K);
            int n0 = (int)q.out.size();
            for (int i = 0; i <= q.a && (long)q.out.size() < q.max_new; i++) { q.out.push_back(q.g[i]); if (q.g[i] == EOS) break; }
            auto e0 = now();
            emit(q, q.out.data() + n0, (int)q.out.size() - n0);
            auto e1 = now();
            commit_slot(state, q.slot, q.a, q.n, st);
            g_emit_ms += ms(e0, e1); g_commit_ms += ms(e1, now());
            q.x = q.g[q.a];
        }
        for (size_t i = 0; i < run.size();) {
            Seq& q = run[i];
            const int P2 = (int)state.tokens[q.slot].size();
            if (q.out.back() == EOS) { q.why = "stop"; finish(i); }
            else if ((long)q.out.size() >= q.max_new) { q.why = "length"; finish(i); }
            else if (P2 + q.K + 1 > MAXLEN) { q.why = "length"; finish(i); }
            else i++;
        }
        auto ph2 = now();
        if (run.empty()) continue;
        if (g_alloc && run.size() > 1) alloc_drafts(run);  // next step's drafts, from the sequences still running
        // ---- MTP over the accepted rows of every sequence (target states compacted into mhin)
        KTS_BEGIN();
        std::vector<SegIn> ms_; int mr = 0, mb = 0;
        for (auto& q : run) {
            CK(cudaMemcpyAsync(s.mhin + (size_t)mr * HH, s.S + (size_t)q.r0 * HH, (size_t)(q.a + 1) * HH * 2, cudaMemcpyDeviceToDevice, st));
            ms_.push_back({q.slot, q.g.data(), q.a + 1, q.P});
            q.mrow = mb++; mr += q.a + 1;  // MTP state of the sequence's last row: row b
        }
        auto ph2b = now();
        mtp_forward(m, state, s, s.mhin, ms_, st);
        if (g_prof) CK(cudaStreamSynchronize(st));
        auto ph2c = now();
        std::vector<const SampleParams*> dsp; std::vector<int> dpos; std::vector<QD> dq(run.size());
        for (auto& q : run) { dsp.push_back(&q.sp); dpos.push_back(q.P + q.a + 2); }
        // QE_PREFIX_GATE=1: a greedy K=4 chain stops once the product of the draft head's own argmax probabilities
        // drops under 0.4. QE_PREFIX_GATE=2 (expected-gain chain): one active sequence. The
        // chain runs up to QE_GATE_KMAX drafts (default SNAPS) while that product, taken at the request's
        // temperature, stays >= QE_GATE_CONT, and a draft whose product is under QE_GATE_KEEP is not verified.
        // Sampled requests keep the adaptive schedule unless QE_GATE_SAMPLED=1 puts them through mode 2 too.
        // With deterministic drafts the draft length does not change a seeded output (sampling.cuh), so
        // that option now changes only the speed; it is left off because it has not been measured.
        // (gate_mode, gate_cont, gate_keep, gate_kmax, gate_sampled: file scope, compared by the handshake)
        const bool solo_ok = g_adaptive && run.size() == 1;
        const bool greedy = run[0].sp.temperature == 0.f;
        const bool use_depth14 = depth_mode14 && solo_ok && g_world==2 && !greedy &&
            run[0].K==4 && !stochastic(dsp[0]) && !g_coupled && !g_qdraft && !gate_sampled;
        const bool gated = gate_mode == 1 && solo_ok && greedy && run[0].K == 4;
        const bool gated2 = gate_mode == 2 && solo_ok && run[0].K > 1 &&
                            (greedy || (gate_sampled && !stochastic(dsp[0])));
        const float gate_it = gated2 && run[0].sp.temperature > 0.f ? 1.f / std::max(0.05f, run[0].sp.temperature) : 1.f;
        float prefix = 1.f;
        std::vector<int> dt;
        bool bgate = g_alloc == 2 && run.size() > 1;
        for (auto* p : dsp) bgate = bgate && !stochastic(p);
        std::vector<float> bit, bcf;
        if (bgate) {
            for (auto& q : run) bit.push_back(q.sp.temperature > 0.f ? 1.f / std::max(0.05f, q.sp.temperature) : 1.f);
            bcf.resize(run.size());
            dt = confident_drafts(s, (int)run.size(), bit.data(), bcf.data(), st);
            for (size_t b = 0; b < run.size(); b++) {
                Seq& q = run[b];
                q.pre = bcf[b]; dq[b].n = 0;
                q.Kn = q.pre >= g_bg_cont ? std::max(1, std::min({q.K, SNAPS, MAXT - 1})) : 1;  // drafts the chain may reach
            }
        } else if (use_depth14) {
            bool more;
            dt.push_back(depth_pick14(s,*dsp[0],dpos[0],0,more,st));
            dq[0]=QD{};
            run[0].Kn=more?4:1;
        } else if (gated2) {
            dt.push_back(confident_draft(s, prefix, st, gate_it));
            dq[0].n = 0;
            run[0].Kn = prefix >= gate_cont ? gate_kmax : 1;
            g_gate_pred += prefix;
        } else if (gated) {
            dt.push_back(confident_draft(s, prefix, st));
            dq[0].n = 0;
            run[0].Kn = prefix >= 0.4f ? 4 : 1;
        } else {
            dt = draft_tokens(s, (int)run.size(), dsp.data(), dpos.data(), dq.data(), st);
        }
        KTS_END(9);
        auto ph3 = now();
        // ---- QE_NGRAM: prompt-lookup drafts in place of the MTP chain (one active sequence, deterministic drafts)
        std::vector<int> ngd;
        if (g_ngram && run.size() == 1 && !bgate && !stochastic(dsp[0]) && !g_coupled && dq[0].n == 0) {
            Seq& q = run[0];
            const int room = std::min({g_ng_k, MAXLEN - (int)state.tokens[q.slot].size() - 2, (int)(q.max_new - (long)q.out.size()) - 1});
            if (room >= 2 && ngram_lookup(state.tokens[q.slot], q.x, room, ngd) && (int)ngd.size() >= 2 && ngd[0] == dt[0]) {
                double e_ng, e_mtp;
                const int L = ng_best(q.ngr.acc / q.ngr.att, 2, (int)ngd.size(), g_ng_c0, g_ng_c1, e_ng);
                ng_best(q.rate.acc / q.rate.att, 1, std::max(1, std::min(SNAPS, MAXT - 1)), g_ng_c0, g_ng_c1 + g_ng_link, e_mtp);
                if (e_ng > e_mtp) { ngd.resize(L); q.ng = true; q.Kn = 1; }
            }
        }
        int Kmax = 0;
        for (size_t b = 0; b < run.size(); b++) { run[b].d = {dt[b]}; run[b].qd = {dq[b]}; Kmax = std::max(Kmax, run[b].Kn); }
        if (run[0].ng) { run[0].d = ngd; run[0].qd.assign(ngd.size(), QD{}); Kmax = 1; }
        if (bgate) {  // ---- gated chains: one MTP pass per level for the sequences still confident, within the row budget
            int rows = 2 * (int)run.size(), j = 1;
            const int maxrows = std::min(g_alloc_rows, DMAX);
            for (;; j++) {
                std::vector<Seq*> who;
                for (auto& q : run) if (q.Kn > j) who.push_back(&q);
                if ((int)who.size() > std::max(0, maxrows - rows)) {  // budget: the most confident chains go on
                    std::vector<Seq*> o = who;
                    std::stable_sort(o.begin(), o.end(), [](const Seq* x, const Seq* y) { return x->pre > y->pre; });
                    for (size_t i = (size_t)std::max(0, maxrows - rows); i < o.size(); i++) o[i]->Kn = j;
                    who.clear();
                    for (auto& q : run) if (q.Kn > j) who.push_back(&q);
                }
                if (who.empty()) break;
                std::vector<SegIn> cs; int c = 0;
                for (auto* w : who) {
                    CK(cudaMemcpyAsync(s.mhin + (size_t)c * HH, s.S + (size_t)w->mrow * HH, HH * 2, cudaMemcpyDeviceToDevice, st));
                    cs.push_back({w->slot, &w->d.back(), 1, w->P + w->a + 1 + j - 1});
                    w->mrow = c; c++;
                }
                mtp_forward(m, state, s, s.mhin, cs, st);
                bit.clear(); bcf.assign(c, 0.f);
                for (auto* w : who) bit.push_back(w->sp.temperature > 0.f ? 1.f / std::max(0.05f, w->sp.temperature) : 1.f);
                std::vector<int> nt = confident_drafts(s, c, bit.data(), bcf.data(), st);
                for (int b = 0; b < c; b++) {
                    Seq* w = who[b];
                    w->pre *= bcf[b];
                    if (w->pre < g_bg_keep) { w->Kn = j; continue; }  // not worth a verification row
                    w->d.push_back(nt[b]); w->qd.push_back(QD{}); rows++;
                    if (w->pre < g_bg_cont) w->Kn = j + 1;
                }
            }
            Kmax = j;  // j - 1 chain levels ran
        }
        // ---- rest of the draft chains, one row per sequence that still needs drafts
        for (int j = 1; j < Kmax && !bgate; j++) {
            KTS_BEGIN();
            std::vector<SegIn> cs; std::vector<Seq*> who; int c = 0;
            for (auto& q : run) {
                if (q.Kn <= j) continue;
                CK(cudaMemcpyAsync(s.mhin + (size_t)c * HH, s.S + (size_t)q.mrow * HH, HH * 2, cudaMemcpyDeviceToDevice, st));
                cs.push_back({q.slot, &q.d.back(), 1, q.P + q.a + 1 + j - 1});
                who.push_back(&q); q.mrow = c; c++;
            }
            mtp_forward(m, state, s, s.mhin, cs, st);
            std::vector<const SampleParams*> csp; std::vector<int> cpos; std::vector<QD> cq(c);
            for (auto* w : who) { csp.push_back(&w->sp); cpos.push_back(w->P + w->a + 2 + j); }
            std::vector<int> nt;
            if (use_depth14) {
                bool more;
                int t=depth_pick14(s,*csp[0],cpos[0],j,more,st);
                KTS_END(10);
                who[0]->d.push_back(t); who[0]->qd.push_back(QD{});
                if(!more)break;
                continue;
            }
            if (gated2) {
                float score;
                int t = confident_draft(s, score, st, gate_it);
                KTS_END(10);
                prefix *= score;
                if (prefix < gate_keep) break;  // not worth a verification row
                who[0]->d.push_back(t); who[0]->qd.push_back(QD{});
                g_gate_pred += prefix;
                if (prefix < gate_cont) break;
                continue;
            }
            if (gated && j + 1 < Kmax) {
                float score;
                nt.push_back(confident_draft(s, score, st));
                cq[0].n = 0;
                prefix *= score;
                if (prefix < 0.4f) Kmax = j + 1;
            } else {
                nt = draft_tokens(s, c, csp.data(), cpos.data(), cq.data(), st);
            }
            for (int b = 0; b < c; b++) { who[b]->d.push_back(nt[b]); who[b]->qd.push_back(cq[b]); }
        }
        if (g_rowstat && g_rank == 0) {  // measured cost of shared steps by row count (QE_STEP_COST / QE_CHAIN_COST calibration)
            static double tr[DMAX + 1] = {}, tch = 0; static long nr_[DMAX + 1] = {}, nch = 0, nst = 0; static bool seen[DMAX + 1] = {};
            static auto pend = now(); static bool have = false;
            auto ph4 = now();
            if (r <= DMAX && !seen[r]) seen[r] = true;  // first step of a row count: its graph is being captured
            else if (have && adm.empty() && r <= DMAX) {  // step-to-step time without the draft chains; a step after an admission is skipped
                tr[r] += ms(pend, ph3); nr_[r]++;
                if (Kmax > 1) { tch += ms(ph3, ph4); nch += Kmax - 1; }
                if (++nst % g_rowstat == 0) {
                    std::string o = "rowstat QE_STEP_COST="; char b[64]; bool first = true;
                    for (int i = 1; i <= DMAX; i++) if (nr_[i] >= 20) { snprintf(b, sizeof b, "%s%d:%.2f", first ? "" : ",", i, tr[i] / nr_[i]); o += b; first = false; }
                    o += " steps";
                    for (int i = 1; i <= DMAX; i++) if (nr_[i]) { snprintf(b, sizeof b, " %d:%ld", i, nr_[i]); o += b; }
                    fprintf(stderr, "%s QE_CHAIN_COST=%.2f (%ld levels)\n", o.c_str(), nch ? tch / nch : 0.0, nch);
                }
            }
            pend = ph4; have = run.size() > 1;
        }
        if (g_step_stats) {  // QE_STEP_STATS=N: wall time of the decode steps (target step, selection, commit, draft chain) and of
            // their selection part (logits made exact, argmax or sampling), by head mode and kind of the first sequence
            static double tot[2][2], sel[2][2]; static long ns[2][2], nt[2][2], nr[2][2], all = 0;
            const int a = lazy_rows(r) ? 1 : 0, b = run[0].sp.temperature > 0.f ? 1 : 0;
            tot[a][b] += ms(ph0, now()); sel[a][b] += ms(ph1, ph1n); ns[a][b]++; nr[a][b] += r; for (auto& q : run) nt[a][b] += q.a + 1;
            if (++all % g_step_stats == 0)
                for (int i = 0; i < 4; i++) if (ns[i / 2][i % 2])
                    fprintf(stderr, "rank %d steps %s %s: %ld steps, %.4f ms/step (selection %.4f), %.3f rows/step, %.3f tokens/step\n", g_rank, i / 2 ? "lazy" : "full",
                            i % 2 ? "sampled" : "greedy", ns[i / 2][i % 2], tot[i / 2][i % 2] / ns[i / 2][i % 2], sel[i / 2][i % 2] / ns[i / 2][i % 2],
                            (double)nr[i / 2][i % 2] / ns[i / 2][i % 2], (double)nt[i / 2][i % 2] / ns[i / 2][i % 2]);
            if (all % g_step_stats == 0) moe_stats_print();
        }
        KTS_MARK();
        if (g_prof) {  // where a shared step's time goes (host enqueue + GPU, as seen from the host)
            static double a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, b1 = 0, b2 = 0, b3 = 0; static long ns = 0, nr = 0;
            static auto prev_end = now(); static bool have_prev = false;
            auto ph4 = now();
            if (r >= g_prof_rows && have_prev) {  // full steps only (QE_PROF_ROWS, default 8)
                a0 += ms(prev_end, ph0); a1 += ms(ph0, ph1); a2 += ms(ph1, ph2); a3 += ms(ph2, ph3); a4 += ms(ph3, ph4); b1 += ms(ph2b, ph2c); b2 += ms(ph2c, ph3); b3 += ms(ph1, ph1n); ns++; nr += r;
                if (ns % 100 == 0) {
                    float ss[4]; CK(cudaMemcpyFromSymbol(ss, g_sstat, sizeof ss));
                    if (g_gate_pred > 0) fprintf(stderr, "rank %d gate: predicted accepted drafts %.0f (all steps), drafts per step %.2f\n", g_rank, g_gate_pred, (double)g_dr / std::max(1L, g_nsq));
                    fprintf(stderr, "rank %d acceptance %.3f, %.2f tokens per sequence-step; sampled rows %.0f: mean p(draft) %.3f, mean p(top-1) %.3f, draft = top-1 %.3f\n",
                            g_rank, (double)g_acc / std::max(1L, g_dr), (double)g_tok / std::max(1L, g_nsq), ss[2], ss[0] / std::max(1.f, ss[2]), ss[1] / std::max(1.f, ss[2]), ss[3] / std::max(1.f, ss[2]));
                }
                fprintf(stderr, "rank %d full steps: %ld, %.1f rows/step: between %.2f, forward %.2f, select+commit %.2f (next_tokens %.2f, emit %.2f, commit %.2f), mtp %.2f (gpu %.2f, argmax %.2f), chain %.2f ms/step\n",
                            g_rank, ns, (double)nr / ns, a0 / ns, a1 / ns, a2 / ns, b3 / ns, g_emit_ms / ns, g_commit_ms / ns, a3 / ns, b1 / ns, b2 / ns, a4 / ns);
            }
            prev_end = ph4; have_prev = true;
        }
    }
    g_wd_stop = true;  // orderly end: the watchdog must not take the closing control connection for a lost peer
    if (ctrl >= 0) close(ctrl);
    return 0;
}

static int serve(const Model& m, Scratch& s, cudaStream_t st) {
    if (NSLOT > 1) return serve_batched(m, s, st);
    State state = make_state();
    warm_up(m, state, s, st);
    int ctrl = g_ctrl;
    LineReader in{g_rank == 0 ? 0 : ctrl};
    if (g_rank == 0) { printf("READY %d\n", MAXLEN); fflush(stdout); }
    fprintf(stderr, "rank %d: serving (context %d tokens)\n", g_rank, MAXLEN);
    std::vector<std::string> pending;  // GEN lines received while a generation was running
    std::string line;
    for (;;) {
        if (!pending.empty()) { line = pending.front(); pending.erase(pending.begin()); }
        else if (!in.next(line, -1)) break;  // EOF: shut down (rank 0's stdin closed, or rank 0 gone)
        std::istringstream is(line); std::string cmd; is >> cmd;
        if (cmd == "PING") { if (g_rank == 0) { printf("PONG\n"); fflush(stdout); } continue; }
        if (cmd == "CANCEL") continue;  // not running: nothing to cancel
        if (cmd != "GEN") { if (g_rank == 0) { printf("ERR - unknown command\n"); fflush(stdout); } continue; }
        std::string id; long max_new = 0, K = 0, n = 0;
        SampleParams sp{0.f, 0, 1.f, 0};
        is >> id >> max_new >> K >> sp.temperature >> sp.top_k >> sp.top_p >> sp.seed >> n;
        std::vector<int> prompt; prompt.reserve(n);
        for (long i = 0; i < n; i++) { long t; if (!(is >> t)) break; prompt.push_back((int)t); }
        std::string err;
        if (n < 1 || (long)prompt.size() != n) err = "bad prompt";
        else if (K < 1 || K + 1 > MAXT) err = "K must be 1.." + std::to_string(MAXT - 1);
        else if (max_new < 1) err = "max_new must be >= 1";
        else if (!(sp.temperature >= 0.f) || !(sp.top_p > 0.f && sp.top_p <= 1.f)) err = "bad sampling parameters";
        else if (n + max_new + MAXT > MAXLEN) err = "context " + std::to_string(n) + " + " + std::to_string(max_new) + " exceeds " + std::to_string(MAXLEN);
        else for (int t : prompt) if (t < 0 || t >= VOCAB) { err = "token id out of range"; break; }
        if (!err.empty()) { if (g_rank == 0) { printf("ERR %s %s\n", id.c_str(), err.c_str()); fflush(stdout); } continue; }
        if (g_rank == 0 && ctrl >= 0) write_all(ctrl, line + "\n");  // the other rank validates the same way
        bool cancel = false;
        auto emit = [&](const int* t, int k) {
            if (g_rank != 0 || k <= 0) return;
            std::string o = "TOK " + id;
            for (int i = 0; i < k; i++) o += " " + std::to_string(t[i]);
            o += "\n"; write_all(1, o);
        };
        auto stop = [&]() {
            if (g_rank != 0) return false;
            std::string l;
            while (in.next(l, 0)) {
                std::istringstream ls(l); std::string c, cid; ls >> c >> cid;
                if (c == "CANCEL" && cid == id) cancel = true;
                else if (c == "PING") { printf("PONG\n"); fflush(stdout); }
                else if (c == "GEN") pending.push_back(l);
            }
            return cancel || in.eof;
        };
        GenStats gs; std::string why;
        std::vector<int> out = generate_spec(m, state, s, prompt, (int)max_new, (int)K, st, gs, emit, stop, &why, sp);
        if (g_rank == 0) {
            printf("END %s %s %zu %ld %.1f %.1f\n", id.c_str(), why.c_str(), out.size(), n, gs.prefill_ms, gs.decode_ms);
            fflush(stdout);
            draft_stats(id, gs, out.size(), sp.temperature);
        }
        if (in.eof && g_rank == 0) break;
    }
    g_wd_stop = true;  // orderly end: the watchdog must not take the closing control connection for a lost peer
    if (ctrl >= 0) close(ctrl);
    return 0;
}
