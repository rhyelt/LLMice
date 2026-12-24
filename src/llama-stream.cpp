#include "llama-stream.h"

#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <string>
#include <deque>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__linux__)
#    include <sys/mman.h>
#    include <unistd.h>
#    ifndef MADV_COLD
#        define MADV_COLD 20
#    endif
#    ifndef MADV_PAGEOUT
#        define MADV_PAGEOUT 21
#    endif
#    define LLAMA_STREAM_SUPPORTED 1
#endif

#ifdef LLAMA_STREAM_SUPPORTED

namespace {

struct range { uintptr_t beg, end; };

size_t range_bytes(const std::vector<range> & rs) {
    size_t n = 0;
    for (const auto & r : rs) { n += r.end - r.beg; }
    return n;
}

// "blk.12.ffn_up.weight" -> 12, otherwise -1
int layer_of(const char * name) {
    if (strncmp(name, "blk.", 4) != 0) {
        return -1;
    }
    int il = 0, n = 0;
    for (const char * p = name + 4; *p >= '0' && *p <= '9' && n < 6; ++p, ++n) {
        il = il * 10 + (*p - '0');
    }
    return n > 0 ? il : -1;
}

struct expert_tensor {
    uintptr_t base;   // first byte of expert 0
    size_t    stride; // bytes per expert
    int64_t   n_expert;
};

struct layer_info {
    std::vector<range>         dense;   // everything except the expert tensors
    std::vector<expert_tensor> experts; // gate / up / down (or the fused gate_up)
    size_t                     dense_bytes = 0;
    bool                       streamed    = false; // dense part is read ahead and released
    bool                       queued      = false; // dense part has been asked for in this pass
};

enum class job_op { WILLNEED, PAGEOUT };

struct job { job_op op; uintptr_t beg, end; };

} // namespace

struct llama_stream::impl {
    size_t page = 4096;
    bool   hard = true; // released layers are reclaimed at once (MADV_PAGEOUT); LLMICE_STREAM_SOFT=1 only marks them cold

    std::vector<layer_info> layers;
    size_t   ahead         = 2;   // streamed layers read ahead
    int64_t  expert_budget = 0;   // bytes of experts kept resident, 0 = unlimited
    int64_t  expert_bytes  = 0;   // bytes of experts requested and not released yet
    std::deque<job> resident_experts; // FIFO of requested expert ranges, released oldest first

    int cur_layer     = -1;
    int cur_exp_layer = -1;

    // the worker that issues the madvise calls, so the compute threads never wait for the kernel
    std::mutex              mu;
    std::condition_variable cv;
    std::deque<job>         queue;
    bool                    stop = false;
    std::vector<std::thread> workers; // several, so the disk sees a queue of requests

    ~impl() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        for (auto & w : workers) { w.join(); }
    }

    void push(const job & j) {
        {
            std::lock_guard<std::mutex> lk(mu);
            queue.push_back(j);
        }
        cv.notify_one();
    }

    void run() {
        constexpr size_t STEP = 8u << 20; // the kernel caps a readahead call, so ask in steps
        for (;;) {
            job j;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop || !queue.empty(); });
                if (queue.empty()) {
                    return;
                }
                j = queue.front();
                queue.pop_front();
            }
            if (j.op == job_op::WILLNEED) {
                for (uintptr_t a = j.beg; a < j.end; a += STEP) {
                    madvise((void *) a, std::min<size_t>(STEP, j.end - a), MADV_WILLNEED);
                }
            } else {
                madvise((void *) j.beg, j.end - j.beg, hard ? MADV_PAGEOUT : MADV_COLD);
            }
        }
    }

    void add_range(std::vector<range> & rs, const ggml_tensor * t) const {
        const uintptr_t beg = (uintptr_t) t->data & ~(uintptr_t) (page - 1);
        const uintptr_t end = ((uintptr_t) t->data + ggml_nbytes(t) + page - 1) & ~(uintptr_t) (page - 1);
        rs.push_back({ beg, end }); // sorted and merged by merge()
    }

    static void merge(std::vector<range> & rs) {
        std::sort(rs.begin(), rs.end(), [](const range & a, const range & b) { return a.beg < b.beg; });
        std::vector<range> out;
        for (const auto & r : rs) {
            if (!out.empty() && r.beg <= out.back().end) {
                out.back().end = std::max(out.back().end, r.end);
            } else {
                out.push_back(r);
            }
        }
        rs.swap(out);
    }

    void request_layer(layer_info & L) {
        for (const auto & r : L.dense) { push({ job_op::WILLNEED, r.beg, r.end }); }
        L.queued = true;
    }

    void release_layer(layer_info & L) {
        for (const auto & r : L.dense) { push({ job_op::PAGEOUT, r.beg, r.end }); }
        L.queued = false;
    }

    // the next `ahead` streamed layers after il, wrapping around: the next token starts again at layer 0
    void read_ahead(int il) {
        const int n = (int) layers.size();
        size_t got = 0;
        for (int k = 1; k < n && got < ahead; ++k) {
            layer_info & L = layers[(il + k) % n];
            if (!L.streamed) {
                continue;
            }
            ++got;
            if (!L.queued) {
                request_layer(L);
            }
        }
    }

    void on_layer(int il) {
        if (il == cur_layer) {
            return;
        }
        // the layer that just finished (on a new pass too: the read-ahead of the last layers already covers the first ones)
        if (cur_layer >= 0 && layers[cur_layer].streamed && layers[cur_layer].queued) {
            release_layer(layers[cur_layer]);
        }
        if (il < cur_layer) {
            cur_exp_layer = -1; // a new pass
        }
        cur_layer = il;
        read_ahead(il);
    }

    // MoE: the selected experts of every projection of this layer, read together
    void on_experts(int il, const ggml_tensor * ids) {
        if (il == cur_exp_layer || ids == nullptr || ids->type != GGML_TYPE_I32 || ids->buffer == nullptr ||
                !ggml_backend_buffer_is_host(ids->buffer) || ids->data == nullptr) {
            return;
        }
        cur_exp_layer = il;
        const size_t n_old = resident_experts.size(); // requests of earlier layers: the only ones that may be released
        const layer_info & L = layers[il];
        for (const auto & e : L.experts) {
            std::vector<char> used((size_t) e.n_expert, 0);
            const int64_t n_used = ids->ne[0], n_tok = ids->ne[1];
            for (int64_t t = 0; t < n_tok; ++t) {
                const int32_t * row = (const int32_t *) ((const char *) ids->data + t * ids->nb[1]);
                for (int64_t i = 0; i < n_used; ++i) {
                    const int32_t x = row[i];
                    if (x >= 0 && x < e.n_expert) { used[x] = 1; }
                }
            }
            for (int64_t x = 0; x < e.n_expert;) {
                if (!used[x]) { ++x; continue; }
                int64_t y = x;
                while (y + 1 < e.n_expert && used[y + 1]) { ++y; }
                const uintptr_t beg = (e.base + x * e.stride) & ~(uintptr_t) (page - 1);
                const uintptr_t end = (e.base + (y + 1) * e.stride + page - 1) & ~(uintptr_t) (page - 1);
                push({ job_op::WILLNEED, beg, end });
                if (expert_budget > 0) {
                    resident_experts.push_back({ job_op::PAGEOUT, beg, end });
                    expert_bytes += (int64_t) (end - beg);
                }
                x = y + 1;
            }
        }
        // release the oldest requests beyond the budget, never the ones just made
        for (size_t k = 0; k < n_old && expert_bytes > expert_budget; ++k) {
            const job j = resident_experts.front();
            resident_experts.pop_front();
            expert_bytes -= (int64_t) (j.end - j.beg);
            push(j);
        }
    }

    void hook(const ggml_tensor * node) {
        const ggml_tensor * w = node->src[0];
        if (w == nullptr) {
            return;
        }
        const int il = layer_of(w->name);
        if (il < 0 || (size_t) il >= layers.size()) {
            return;
        }
        if (node->op == GGML_OP_MUL_MAT_ID) {
            on_experts(il, node->src[2]);
            on_layer(il);
        } else if (node->op == GGML_OP_MUL_MAT) {
            on_layer(il);
        }
    }

    static void tap(void * user_data, const ggml_tensor * node) {
        static_cast<impl *>(user_data)->hook(node);
    }
};

using set_hook_fn = void (*)(ggml_cpu_node_hook_t, void *);

static set_hook_fn find_set_hook() {
    static const set_hook_fn fn = [] {
        ggml_backend_reg_t reg = ggml_backend_reg_by_name("CPU");
        return reg == nullptr ? nullptr : (set_hook_fn) ggml_backend_reg_get_proc_address(reg, "ggml_cpu_set_node_hook");
    }();
    return fn;
}

llama_stream::llama_stream() : pimpl(new impl()) {}

llama_stream::~llama_stream() = default;

void llama_stream::install() {
    if (auto f = find_set_hook()) { f(&llama_stream::impl::tap, pimpl.get()); }
}

void llama_stream::uninstall() {
    if (auto f = find_set_hook()) { f(nullptr, nullptr); }
}

size_t llama_stream::n_streamed_layers() const {
    size_t n = 0;
    for (const auto & L : pimpl->layers) { n += L.streamed ? 1 : 0; }
    return n;
}

// bytes of RAM this process may fill: what the system has available, or the cgroup limit if that is lower
static int64_t auto_limit(int64_t overhead) {
    int64_t avail = 0;
    if (FILE * f = fopen("/proc/meminfo", "r")) {
        char line[256];
        while (fgets(line, sizeof(line), f)) {
            long long kb = 0;
            if (sscanf(line, "MemAvailable: %lld kB", &kb) == 1) { avail = kb * 1024; break; }
        }
        fclose(f);
    }
    // a cgroup (container, systemd scope) can cap the process below the machine's RAM
    if (FILE * f = fopen("/proc/self/cgroup", "r")) {
        char line[512], path[480] = {};
        while (fgets(line, sizeof(line), f)) {
            if (sscanf(line, "0::%479s", path) == 1) { break; }
        }
        fclose(f);
        if (path[0] != 0) {
            const std::string base = std::string("/sys/fs/cgroup") + (strcmp(path, "/") == 0 ? "" : path);
            unsigned long long mx = 0;
            if (FILE * g = fopen((base + "/memory.max").c_str(), "r")) {
                if (fscanf(g, "%llu", &mx) != 1) { mx = 0; }
                fclose(g);
            }
            if (mx > 0) {
                avail = avail > 0 ? std::min<int64_t>(avail, (int64_t) mx) : (int64_t) mx;
            }
        }
    }
    if (avail <= 0) {
        return 0;
    }
    // the context's own buffers are known; the rest of the process (code, libraries, server) gets a margin
    return avail - overhead - (128 << 20) - avail / 64;
}

std::unique_ptr<llama_stream> llama_stream::create(const llama_model & model, int64_t max_resident, int64_t overhead) {
    if (max_resident < 0) {
        max_resident = auto_limit(overhead);
    }
    if (max_resident <= 0 || find_set_hook() == nullptr) {
        return nullptr;
    }
    std::unique_ptr<llama_stream> s(new llama_stream());
    impl & I = *s->pimpl;
    I.page = (size_t) sysconf(_SC_PAGESIZE);
    I.hard = getenv("LLMICE_STREAM_SOFT") == nullptr;

    const auto maps = model.get_mappings();
    auto mapped = [&](const ggml_tensor * t) {
        if (t->data == nullptr || t->buffer == nullptr || !ggml_backend_buffer_is_host(t->buffer)) {
            return false;
        }
        for (const auto & m : maps) {
            if ((const char *) t->data >= (const char *) m.addr && (const char *) t->data + ggml_nbytes(t) <= (const char *) m.addr + m.size) {
                return true;
            }
        }
        return false;
    };

    int n_layer = 0;
    for (const auto & [name, t] : model.tensors_by_name) {
        n_layer = std::max(n_layer, layer_of(name.c_str()) + 1);
    }
    if (n_layer == 0 || maps.empty()) {
        LLAMA_LOG_DEBUG("%s: no layers (%d) or mappings (%zu)\n", __func__, n_layer, maps.size());
        return nullptr;
    }
    I.layers.resize(n_layer);

    size_t total = 0, other = 0;
    bool   moe = false;
    for (const auto & [name, t] : model.tensors_by_name) {
        if (!mapped(t)) {
            continue;
        }
        const size_t nb = ggml_nbytes(t);
        total += nb;
        const int il = layer_of(name.c_str());
        if (il < 0) {
            other += nb;
            continue;
        }
        layer_info & L = I.layers[il];
        if (name.find("_exps") != std::string::npos && t->ne[2] > 1) {
            L.experts.push_back({ (uintptr_t) t->data, (size_t) t->nb[2], t->ne[2] });
            moe = true;
        } else {
            I.add_range(L.dense, t);
        }
    }
    for (auto & L : I.layers) {
        impl::merge(L.dense);
        L.dense_bytes = range_bytes(L.dense);
    }

    LLAMA_LOG_DEBUG("%s: %d layers, %zu mappings, mapped weights %zu MiB\n", __func__, n_layer, maps.size(), total >> 20);
    if ((int64_t) total <= max_resident) {
        return nullptr; // everything fits: the page cache already does the right thing
    }

    size_t dense_total = 0, dense_max = 0;
    for (const auto & L : I.layers) {
        dense_total += L.dense_bytes;
        dense_max    = std::max(dense_max, L.dense_bytes);
    }

    LLAMA_LOG_DEBUG("%s: other %zu MiB, dense total %zu MiB (max layer %zu MiB), moe %d\n", __func__, other >> 20, dense_total >> 20, dense_max >> 20, (int) moe);
    const int64_t room = max_resident - (int64_t) other;
    size_t pinned = 0, n_stream = 0;
    if (moe && (int64_t) dense_total < room) {
        // the attention and shared weights stay resident, the experts take the rest
        I.expert_budget = getenv("LLMICE_STREAM_EXPERT_EVICT") ? room - (int64_t) dense_total : 0;
        pinned = dense_total;
    } else {
        // keep a prefix of the layers resident and stream the others through a window
        const int64_t keep = room - (int64_t) (I.ahead + 1) * (int64_t) dense_max;
        for (auto & L : I.layers) {
            if ((int64_t) (pinned + L.dense_bytes) <= keep) {
                pinned += L.dense_bytes;
            } else {
                L.streamed = true;
                ++n_stream;
            }
        }
        if (moe) {
            I.expert_budget = getenv("LLMICE_STREAM_EXPERT_EVICT") ? std::max<int64_t>(room / 4, 64 << 20) : 0;
        }
    }

    LLAMA_LOG_INFO("%s: weights %.0f MiB, limit %.0f MiB: %zu of %d layers streamed (window %zu), %.0f MiB kept resident%s\n",
            __func__, total / 1048576.0, max_resident / 1048576.0, n_stream, n_layer, I.ahead, (pinned + other) / 1048576.0,
            moe ? ", MoE experts read on demand" : "");

    const char * nt = getenv("LLMICE_STREAM_THREADS");
    const int n_workers = std::max(1, std::min(8, nt ? atoi(nt) : 2));
    for (int i = 0; i < n_workers; ++i) {
        I.workers.emplace_back([&I] { I.run(); });
    }
    return s;
}

#else // not Linux

struct llama_stream::impl {};
llama_stream::llama_stream() {}
llama_stream::~llama_stream() = default;
void llama_stream::install() {}
void llama_stream::uninstall() {}
size_t llama_stream::n_streamed_layers() const { return 0; }
std::unique_ptr<llama_stream> llama_stream::create(const llama_model &, int64_t, int64_t) { return nullptr; }

#endif
