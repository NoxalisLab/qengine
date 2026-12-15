// ---------------------------------------------------------------------------------------------
// Start-up handshake between the two ranks.
//
// Handshake (hs_check, right after NCCL is up, before anything else is exchanged): each rank sends
// the other one fixed-size record over NCCL with
//   - the exchange protocol number QE_PROTO (bumped by hand whenever a packet format, the placement
//     of experts, the draft schedule or the serving protocol changes in a way no setting describes),
//   - the build identifier of the binary (QE_BUILD_ID: a hash of the sources when built by the
//     Makefile or the Dockerfile, else the compilation date and time; plus the compiler versions),
//   - the EFFECTIVE value (after defaults and clamping) of every setting that must be the same on
//     both ranks: anything that changes an exchange (length, format, order), the placement of
//     experts, the draft schedule, the confidence gate, or the numbers a rank computes,
//   - the size and a hash of the draft-head file, the names and sizes of the checkpoint files, the
//     C library version (host exp/pow take part in schedule decisions, see confident_draft),
//   - every other QE_* / QENGINE_* environment variable not known to be local to a node (a variable
//     added later is compared as raw text until it is listed here).
// Any difference: both ranks print the item with both values and exit; nothing is served.
// Not compared (local to a node, or diagnosis only): see hs_local below.
//
// The record's size and its first 128 bytes (magic, protocol, count, build) never change, so that two
// different builds can still tell each other apart.
// ---------------------------------------------------------------------------------------------
#pragma once
#include <dirent.h>
#include <fcntl.h>
#include <gnu/libc-version.h>
#include <set>
#include <sys/mman.h>
#include <sys/stat.h>
extern char** environ;

constexpr uint32_t QE_PROTO = 3;  // 2: self-describing RDMA packets (described by the flag word), schedule checksum in STEP / agree;
                                  // 3: lazy LM head (anchor exchange), multi-sequence draft allocation, single-graph exchanges
#ifndef QE_BUILD_ID
#define QE_BUILD_ID __DATE__ " " __TIME__
#endif
#define QE_STR2(x) #x
#define QE_STR(x) QE_STR2(x)
static const char* qe_build() {
    return QE_BUILD_ID " cuda " QE_STR(__CUDACC_VER_MAJOR__) "." QE_STR(__CUDACC_VER_MINOR__) "." QE_STR(__CUDACC_VER_BUILD__) " cxx " __VERSION__;
}

constexpr int HS_MAX = 127;
constexpr uint32_t HS_MAGIC = 0x53484551u;  // "QEHS"
struct HsItem { char name[40]; char val[88]; };
struct HsBlob { uint32_t magic, proto, n, rank; char build[112]; HsItem it[HS_MAX]; };
static_assert(sizeof(HsBlob) == 16384, "the handshake record is a fixed 16 KiB");

static uint64_t hs_hash(const void* p, size_t n, uint64_t h = 0x9E3779B97F4A7C15ull) {
    const unsigned char* c = (const unsigned char*)p;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) { uint64_t w; memcpy(&w, c + i, 8); h = (h ^ w) * 0x100000001B3ull; h ^= h >> 29; }
    for (; i < n; i++) { h = (h ^ c[i]) * 0x100000001B3ull; h ^= h >> 29; }
    return h;
}
static std::string hs_hex(uint64_t h) { char b[20]; snprintf(b, sizeof b, "%016llx", (unsigned long long)h); return b; }
// Size and hash of a whole file ("none" for no file).
static std::string hs_file(const char* path) {
    if (!path || !*path) return "none";
    int fd = open(path, O_RDONLY);
    if (fd < 0) return std::string("unreadable (") + strerror(errno) + ")";
    struct stat sb; fstat(fd, &sb);
    std::string out = std::to_string((long long)sb.st_size) + " bytes";
    if (sb.st_size > 0) {
        void* m = mmap(nullptr, sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m == MAP_FAILED) out += ", unreadable";
        else { out += ", hash " + hs_hex(hs_hash(m, sb.st_size)); munmap(m, sb.st_size); }
    }
    close(fd);
    return out;
}
// Names and sizes of the checkpoint's weight files (their content is not read here), and config.json.
static std::string hs_model(const char* dir) {
    std::vector<std::string> v; long long total = 0;
    if (DIR* d = opendir(dir)) {
        while (dirent* e = readdir(d)) {
            std::string n = e->d_name;
            if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") {
                struct stat sb{}; stat((std::string(dir) + "/" + n).c_str(), &sb);
                v.push_back(n + ":" + std::to_string((long long)sb.st_size)); total += sb.st_size;
            }
        }
        closedir(d);
    }
    std::sort(v.begin(), v.end());
    std::string all; for (auto& x : v) all += x + "\n";
    all += hs_file((std::string(dir) + "/config.json").c_str());
    return std::to_string(v.size()) + " weight files, " + std::to_string(total) + " bytes, digest " + hs_hex(hs_hash(all.data(), all.size()));
}

// Variables that may differ between the nodes: addresses, devices, diagnosis, time-outs, the HTTP front.
static const std::set<std::string>& hs_local() {
    static const std::set<std::string> s = {
        "QE_RANK", "QE_NCCL_ID", "QE_CTRL_HOST", "QE_CTRL_PORT", "QE_ROLE", "QE_CPUS", "QE_IMAGE", "QE_MODEL_DIR_HOST",
        "QE_RDMA_DEV", "QE_RDMA_PORT", "QE_RDMA_GID", "QE_RDMA_CPU", "QE_RDMA_BLOCKS", "QE_RDMA_TIMEOUT_MS", "QE_RDMA_SELFTEST_FAIL", "QE_RDMA_FAULT_SEQ",
        "QE_PEER_GRACE_MS", "QE_SEGTIME", "QE_PROF", "QE_PROF_ROWS", "QE_PREFETCH_MB",
        // statistics printed by a rank (no exchange, no decision depends on them)
        "QE_LAZY_STATS", "QE_STEP_STATS", "QE_ROWSTAT", "QE_DRAFT_STATS",
        // diagnosis build (-DQE_KT): timestamps read back by each rank on its own
        "QE_KT_SERVE", "QE_KT_OUT",
        // read by rank 0 only: its control lines tell the other rank which step they belong to
        "QE_STEP_AHEAD",
        // read by the HTTP front only (rank 0's node)
        "QE_MODEL_DIR", "QE_ENGINE", "QE_HOST", "QE_PORT", "QE_SERVED_NAME", "QE_API_KEY", "QE_MAX_QUEUE", "QE_DEFAULT_MAX_TOKENS",
        "QE_DRAFTS", "QE_STALL_SECONDS", "QE_AUTO_SEED", "QE_LOAD_THREADS", "QE_LOAD_PREFETCH", "QE_LOAD_SUM",
    };
    return s;
}

static int prefill_chunk() { return getenv("QE_PREFILL_CHUNK") ? atoi(getenv("QE_PREFILL_CHUNK")) : 1024; }

// Everything that has to match, as (name, value) pairs in a fixed order.
static std::vector<std::pair<std::string, std::string>> hs_items(int argc, char** argv, bool rdma_requested) {
    std::vector<std::pair<std::string, std::string>> v; std::set<std::string> known;
    auto S = [&](const char* name, const std::string& val) { v.push_back({name, val}); known.insert(name); };
    auto N = [&](const char* name, long long val) { S(name, std::to_string(val)); };
    auto F = [&](const char* name, double val) { char b[40]; snprintf(b, sizeof b, "%.9g", val); S(name, b); };
    auto R = [&](const char* name) { const char* e = getenv(name); S(name, e ? std::string("'") + e + "'" : "unset"); };  // raw text
    const std::string mode = argv[1];
    S("glibc", gnu_get_libc_version());
    S("mode", mode);
    S("checkpoint", hs_model(argv[2]));
    if (mode != "serve") {  // one-shot modes: same token file and arguments
        S("token file", argc > 3 ? hs_file(argv[3]) : "none");
        std::string a; for (int i = 4; i < argc; i++) a += std::string(i > 4 ? " " : "") + argv[i];
        S("arguments", a);
    }
    S("QE_MTP_WEIGHTS", hs_file(getenv("QE_MTP_WEIGHTS")));
    S("QE_MTP_HOT", hs_file(mtp_hot_path().c_str()));  // draft head rows (drafts only; "none" when off)  // the draft head decides the drafts, hence the rows of every step
    // exchanges and placement
    N("QE_WORLD", g_world); N("QE_NO_COMM", g_no_comm); N("QE_EXCHANGE", g_exchange);
    N("QE_RDMA", rdma_requested);  // requested; whether it is in use is agreed by rx_init
    N("QE_MOE_WHOLE", g_moe_whole); N("QE_BALANCE", g_balance);
    N("QE_PARITY_ROWS", g_parity_rows); N("QE_PROMPT_PARITY_ROWS", g_prompt_parity_rows); N("QE_PROMPT_OWN", g_prompt_own);
    N("QE_GEMV_ROWS", g_gemv_rows); N("QE_GEMM_ROWS", g_gemm_rows);
    N("QE_BALANCE_ROWS", g_balance_rows); N("QE_HC_FUSE_ROWS", g_hc_fuse_rows); N("QE_GRAPH_RX", g_inline_rx);
    // LM head: the lazy head exchanges its anchors (the exchange exists only when it is on)
    { char b[64]; snprintf(b, sizeof b, "%d (bits %d,%d, kmax %d, max rows %d)", (int)g_lazy_head, g_lazy_b1, g_lazy_bk, g_lazy_kmax, g_lazy_maxrows); S("QE_LAZY_HEAD", b); }
    known.insert("QE_LAZY_KMAX"); known.insert("QE_LAZY_MAXROWS"); N("QE_LAZY_CHECK", g_lazy_check); R("QE_LAZY_AB"); R("QE_FUSE_AB"); R("QE_DEPTH_THR_AB");
    N("QE_SPARSE_SAMPLE", sparse_mode); N("QE_TRIM", trim_plan); N("QE_DEPTH_GATE", depth_mode14); F("QE_DEPTH_THR", depth_thr14);  // sparse sampler, trimmed grids, depth gate
    // sizes
    N("QE_MAX_CONTEXT", MAXLEN); N("QE_SLOTS", NSLOT); N("QE_PREFILL_CHUNK", prefill_chunk());
    N("QE_PROMPT_CACHE", g_pc_n); N("QE_PROMPT_CACHE_LEN", g_pc_len); N("QE_SHARE_PROMPT", g_share);
    // draft schedule and gate
    N("QE_ADAPTIVE", g_adaptive); { char b[64]; snprintf(b, sizeof b, "%.17g,%.17g", g_kc0, g_kc1); S("QE_KCOST", b); }
    N("QE_BATCH_ROWS", g_batch_rows); N("QE_SAMPLED_DRAFTS", g_qdraft);
    N("QE_PREFIX_GATE", gate_mode); F("QE_GATE_CONT", gate_cont); F("QE_GATE_KEEP", gate_keep); N("QE_GATE_KMAX", gate_kmax); N("QE_GATE_SAMPLED", gate_sampled);
    N("QE_COUPLED_DRAFTS", g_coupled);
    N("QE_NGRAM", g_ngram); N("QE_NGRAM_MIN", g_ng_min); N("QE_NGRAM_MAXM", g_ng_maxm); N("QE_NGRAM_K", g_ng_k); N("QE_NGRAM_WIN", g_ng_win);
    { char b[96]; snprintf(b, sizeof b, "%.17g,%.17g,%.17g", g_ng_c0, g_ng_c1, g_ng_link); S("QE_NGRAM_COST", b); }
    // draft allocation between the sequences of a shared step (host decisions taken by each rank)
    N("QE_ALLOC", g_alloc); F("QE_BGATE_CONT", g_bg_cont); F("QE_BGATE_KEEP", g_bg_keep); N("QE_ALLOC_ROWS", g_alloc_rows);
    { char b[40]; snprintf(b, sizeof b, "%.17g", g_chain_cost); S("QE_CHAIN_COST", b); } R("QE_STEP_COST");
    // kernels and numerics of a rank's own partials (no exchange depends on them, but the result does)
    N("QE_FUSE_UP", g_fuse_up); N("QE_FUSE_NORM", g_fuse_norm); N("QE_HC_W", g_hc_w); N("QE_ATT_EXACT", g_att_exact); N("QE_SPLIT_ATTN", g_split_attn);
    N("QE_FUSE_MOE", g_fuse_moe); N("QE_MOE_STATS", g_moe_stats); N("QE_FUSE_CHECK", g_fuse_check);  // fuse1.cuh
    N("QE_PDL", g_pdl); R("QE_PDL_LINES"); N("graphs (QENGINE_NO_GRAPHS, QE_PROF>=2)", g_use_graphs); known.insert("QENGINE_NO_GRAPHS");
    { char b[40]; snprintf(b, sizeof b, "%d,%d", g_aux_l[0], g_aux_l[1]); S("QE_AUX_LAYERS", b); }
    R("QE_SCORE_CHUNK"); R("QE_GEMM_BENCH"); R("QE_BENCH_T");
    // any other engine variable: compared as raw text (its value is not sent, only a hash)
    std::vector<std::pair<std::string, std::string>> other;
    for (char** e = environ; e && *e; e++) {
        const char* eq = strchr(*e, '=');
        if (!eq || (strncmp(*e, "QE_", 3) && strncmp(*e, "QENGINE_", 8))) continue;
        std::string name(*e, eq - *e);
        if (known.count(name) || hs_local().count(name)) continue;
        other.push_back({name, "set, hash " + hs_hex(hs_hash(eq + 1, strlen(eq + 1)))});
    }
    std::sort(other.begin(), other.end());
    for (auto& o : other) v.push_back(o);
    return v;
}

static void hs_put(char* dst, size_t cap, const std::string& s) {  // truncated values keep a hash of the whole
    std::string t = s.size() < cap ? s : s.substr(0, cap - 20) + "~" + hs_hex(hs_hash(s.data(), s.size()));
    memset(dst, 0, cap); memcpy(dst, t.data(), std::min(t.size(), cap - 1));
}

// Both ranks call this once NCCL is up. Returns only when everything matches.
static void hs_check(int argc, char** argv, bool rdma_requested) {
    if (g_world != 2) return;
    auto items = hs_items(argc, argv, rdma_requested);
    static HsBlob me, all[2];
    memset(&me, 0, sizeof me);
    me.magic = HS_MAGIC; me.proto = QE_PROTO; me.rank = g_rank; me.n = (uint32_t)std::min<size_t>(items.size(), HS_MAX);
    hs_put(me.build, sizeof me.build, qe_build());
    if (items.size() > HS_MAX) {  // more items than the record holds: the tail is folded into the last one
        std::string rest; for (size_t i = HS_MAX - 1; i < items.size(); i++) rest += items[i].first + "=" + items[i].second + "\n";
        items[HS_MAX - 1] = {"other settings", "hash " + hs_hex(hs_hash(rest.data(), rest.size()))};
    }
    for (uint32_t i = 0; i < me.n; i++) { hs_put(me.it[i].name, sizeof me.it[i].name, items[i].first); hs_put(me.it[i].val, sizeof me.it[i].val, items[i].second); }
    char* d; CK(cudaMalloc(&d, 2 * sizeof(HsBlob)));
    CK(cudaMemcpy(d + g_rank * sizeof(HsBlob), &me, sizeof me, cudaMemcpyHostToDevice));
    NC(ncclAllGather(d + g_rank * sizeof(HsBlob), d, sizeof(HsBlob), ncclUint8, g_comm, 0));
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(all, d, sizeof all, cudaMemcpyDeviceToHost)); CK(cudaFree(d));
    int bad = 0;
    auto diff = [&](const std::string& what, const std::string& a, const std::string& b) {
        fprintf(stderr, "rank %d: handshake mismatch: %s: rank 0 has %s, rank 1 has %s\n", g_rank, what.c_str(), a.c_str(), b.c_str()); bad++;
    };
    for (auto& b : all) { b.build[sizeof b.build - 1] = 0; b.n = std::min<uint32_t>(b.n, HS_MAX); for (auto& it : b.it) { it.name[sizeof it.name - 1] = 0; it.val[sizeof it.val - 1] = 0; } }
    if (all[0].magic != HS_MAGIC || all[1].magic != HS_MAGIC) diff("handshake record", hs_hex(all[0].magic), hs_hex(all[1].magic));
    else {
        if (all[0].proto != all[1].proto) diff("exchange protocol (QE_PROTO)", std::to_string(all[0].proto), std::to_string(all[1].proto));
        if (strcmp(all[0].build, all[1].build)) diff("build of the qengine binary (both nodes must run the same build)", std::string("[") + all[0].build + "]", std::string("[") + all[1].build + "]");
        std::map<std::string, std::string> m[2]; std::vector<std::string> names;
        for (int r = 0; r < 2; r++) for (uint32_t i = 0; i < all[r].n; i++) {
            if (!m[0].count(all[r].it[i].name) && !m[1].count(all[r].it[i].name)) names.push_back(all[r].it[i].name);
            m[r][all[r].it[i].name] = all[r].it[i].val;
        }
        for (auto& n : names) {
            const std::string a = m[0].count(n) ? m[0][n] : "(not set)", b = m[1].count(n) ? m[1][n] : "(not set)";
            if (a != b) diff(n, a, b);
        }
    }
    if (bad) {
        fprintf(stderr, "rank %d: FATAL: the two ranks do not match (%d difference%s above); refusing to start\n", g_rank, bad, bad > 1 ? "s" : "");
        fflush(stderr); _exit(1);
    }
    fprintf(stderr, "rank %d: handshake ok (protocol %u, %u settings and files identical on both ranks, build %s)\n", g_rank, QE_PROTO, me.n, me.build);
}
