#include "llama-triattn.h"

#include "llama-hparams.h"
#include "llama-impl.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache.h"
#include "llama-memory.h"
#include "llama-model.h"

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <thread>

// the statistics are only trusted after this many (decayed) queries
static constexpr double TRIATTN_MIN_WEIGHT = 32.0;

struct llama_triattn_params llama_triattn_default_params(void) {
    llama_triattn_params p = {};
    p.budget        = 0;
    p.interval      = 128;
    p.n_sink        = 4;
    p.n_recent      = 64;
    p.max_offset    = 4096;
    p.mode          = LLAMA_TRIATTN_MODE_TRIG;
    p.norm_weight   = 1.0f;
    p.decay         = 0.9995f;
    p.recent_mix    = 0.6f;
    p.auto_compress = true;
    return p;
}

llama_triattn::llama_triattn(const llama_model & model, const llama_triattn_params & p, int n_threads) :
    model(model), params(p), n_threads(std::max(1, n_threads)) {
    layers.resize(model.hparams.n_layer());
}

llama_kv_cache * llama_triattn::base_cache(llama_memory_i * mem) {
    if (auto * kv = dynamic_cast<llama_kv_cache *>(mem)) {
        return kv;
    }
    if (auto * iswa = dynamic_cast<llama_kv_cache_iswa *>(mem)) {
        return iswa->get_base();
    }
    return nullptr;
}

bool llama_triattn::supports(llama_memory_i * mem) const {
    llama_kv_cache * kv = base_cache(mem);
    if (kv == nullptr) {
        return false;
    }
    if (params.mode == LLAMA_TRIATTN_MODE_RECENT || params.mode == LLAMA_TRIATTN_MODE_RANDOM) {
        return true; // no key access needed
    }
    if (kv->get_n_rot_k() != 0) {
        return false; // keys stored through a Hadamard rotation (quantized K cache)
    }
    const ggml_type tk = kv->type_k();
    return tk == GGML_TYPE_F32 || tk == GGML_TYPE_F16 || tk == GGML_TYPE_BF16;
}

//
// online statistics of the pre-RoPE queries
//

void llama_triattn::tap(void * user_data, const ggml_tensor * rope) {
    const char * name = rope->name;
    if (strncmp(name, "Qcur-", 5) != 0) {
        return;
    }
    static_cast<llama_triattn *>(user_data)->observe(atoi(name + 5), rope);
}

// looked up through the backend registry, so it also works when the CPU backend is a loadable module
static void set_rope_tap(ggml_cpu_rope_tap_t fn, void * user_data) {
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CPU");
    if (reg == nullptr) {
        return;
    }
    auto * set = (void (*)(ggml_cpu_rope_tap_t, void *)) ggml_backend_reg_get_proc_address(reg, "ggml_cpu_set_rope_tap");
    if (set != nullptr) {
        set(fn, user_data);
    }
}

void llama_triattn::install()   { set_rope_tap(&llama_triattn::tap, this); }
void llama_triattn::uninstall() { set_rope_tap(nullptr, nullptr); }

void llama_triattn::observe(int il, const ggml_tensor * rope) {
    if (il < 0 || (size_t) il >= layers.size()) {
        return;
    }
    layer_stats & L = layers[il];
    if (L.bad) {
        return;
    }

    const ggml_tensor * q = rope->src[0];
    if (q == nullptr || q->type != GGML_TYPE_F32 || q->ne[3] != 1 || q->data == nullptr) {
        L.bad = true;
        return;
    }

    int32_t op[16];
    memcpy(op, rope->op_params, sizeof(op));
    const int mode = op[2];
    if (mode & GGML_ROPE_TYPE_MROPE) {
        L.bad = true; // M-RoPE / vision RoPE carry several positions per token
        return;
    }

    const int32_t d = (int32_t) q->ne[0], n_head = (int32_t) q->ne[1], n_tok = (int32_t) q->ne[2];
    const int32_t n_dims = op[1];
    if (n_dims <= 0 || n_dims > d || (n_dims & 1)) {
        L.bad = true;
        return;
    }

    if (!L.seen) {
        L.seen   = true;
        L.d      = d;
        L.n_head = n_head;
        L.n_dims = n_dims;
        L.neox   = (mode & GGML_ROPE_TYPE_NEOX) != 0;
        L.sum_q.assign((size_t) n_head * d, 0.0);
        L.sum_norm.assign((size_t) n_head * (n_dims / 2), 0.0);
        L.fast_q.assign((size_t) n_head * d, 0.0);
    } else if (L.d != d || L.n_head != n_head || L.n_dims != n_dims) {
        return; // a different shape under the same name: ignore
    }
    memcpy(L.op_params, op, sizeof(op));
    L.freq_factors = rope->src[2];

    // exponential forgetting, applied once per batch
    if (params.decay < 1.0f) {
        const double g = std::pow((double) params.decay, (double) n_tok);
        for (auto & v : L.sum_q)    { v *= g; }
        for (auto & v : L.sum_norm) { v *= g; }
        L.weight *= g;
    }

    // the newest queries, kept with a short memory: they say what the model is looking for right now
    {
        const int32_t n_fast = std::min(n_tok, 48);
        const double  gf     = 0.93;
        const double  gb     = std::pow(gf, (double) n_fast);
        for (auto & v : L.fast_q) { v *= gb; }
        L.fast_weight *= gb;
        for (int32_t t = n_tok - n_fast; t < n_tok; ++t) {
            const double w = std::pow(gf, (double) (n_tok - 1 - t));
            const char * base = (const char *) q->data + (size_t) t * q->nb[2];
            for (int32_t h = 0; h < n_head; ++h) {
                const float * x = (const float *) (base + (size_t) h * q->nb[1]);
                double * fq = L.fast_q.data() + (size_t) h * d;
                for (int32_t i = 0; i < d; ++i) { fq[i] += w * x[i]; }
            }
            L.fast_weight += w;
        }
    }

    // a prompt batch can hold thousands of tokens: sample at most 32 of them, each standing for `step` tokens
    const int32_t step = std::max(1, n_tok / 32);
    const int32_t half = n_dims / 2;
    for (int32_t t = 0; t < n_tok; t += step) {
        const char * base = (const char *) q->data + (size_t) t * q->nb[2];
        for (int32_t h = 0; h < n_head; ++h) {
            const float * x = (const float *) (base + (size_t) h * q->nb[1]);
            double * sq = L.sum_q.data()    + (size_t) h * d;
            double * sn = L.sum_norm.data() + (size_t) h * half;
            for (int32_t i = 0; i < d; ++i) {
                sq[i] += (double) step * x[i];
            }
            for (int32_t f = 0; f < half; ++f) {
                const int32_t i0 = L.neox ? f : 2 * f;
                const int32_t i1 = L.neox ? f + half : 2 * f + 1;
                sn[f] += (double) step * std::sqrt((double) x[i0] * x[i0] + (double) x[i1] * x[i1]);
            }
        }
        L.weight += step;
    }
}

//
// the virtual query: E[q] rotated to the next position and averaged over future offsets, through the model's own RoPE
//
bool llama_triattn::virtual_query(int il, int32_t pos_q, std::vector<float> & out, std::vector<float> & coef) const {
    const layer_stats & L = layers[il];
    if (!L.seen || L.bad || L.weight < TRIATTN_MIN_WEIGHT) {
        return false;
    }

    const int32_t d = L.d, n_head = L.n_head, n_dims = L.n_dims, half = n_dims / 2;

    std::vector<int32_t> offsets;
    for (int64_t o = 1; o <= std::max(1, params.max_offset); o *= 2) {
        offsets.push_back((int32_t) o);
    }
    const int32_t n_off = (int32_t) offsets.size();

    ggml_init_params ip = {
        /*.mem_size   =*/ 16 * ggml_tensor_overhead() + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) {
        return false;
    }
    ggml_backend_t be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (be == nullptr) {
        ggml_free(ctx);
        return false;
    }

    // E[q] and the band-norm excess E|q_f| - |E q_f|, per head
    std::vector<float> mean(n_head * (size_t) d);
    coef.assign((size_t) n_head * half, 0.0f);
    for (int32_t h = 0; h < n_head; ++h) {
        for (int32_t i = 0; i < d; ++i) {
            double m = L.sum_q[(size_t) h * d + i] / L.weight;
            if (L.fast_weight > 1.0 && params.recent_mix > 0.0f) {
                m = (1.0 - params.recent_mix) * m + params.recent_mix * L.fast_q[(size_t) h * d + i] / L.fast_weight;
            }
            mean[(size_t) h * d + i] = (float) m;
        }
        for (int32_t f = 0; f < half; ++f) {
            const int32_t i0 = L.neox ? f : 2 * f;
            const int32_t i1 = L.neox ? f + half : 2 * f + 1;
            const double  m0 = mean[(size_t) h * d + i0], m1 = mean[(size_t) h * d + i1];
            const double  en = L.sum_norm[(size_t) h * half + f] / L.weight;
            coef[(size_t) h * half + f] = (float) std::max(0.0, en - std::sqrt(m0 * m0 + m1 * m1));
        }
    }

    ggml_tensor * a   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, n_head, n_off);
    ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_off);
    ggml_tensor * ff  = nullptr;
    std::vector<float> ff_data;
    if (L.freq_factors != nullptr && L.freq_factors->ne[0] >= half) {
        ff = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, L.freq_factors->ne[0]);
        ff_data.resize((size_t) L.freq_factors->ne[0]);
        ggml_backend_tensor_get(L.freq_factors, ff_data.data(), 0, ff_data.size() * sizeof(float));
    }

    float fb, fs, ef, af, bf, bs;
    memcpy(&fb, L.op_params + 5, 4); memcpy(&fs, L.op_params + 6, 4); memcpy(&ef, L.op_params + 7, 4);
    memcpy(&af, L.op_params + 8, 4); memcpy(&bf, L.op_params + 9, 4); memcpy(&bs, L.op_params + 10, 4);
    ggml_tensor * r = ggml_rope_ext(ctx, a, pos, ff, n_dims, L.op_params[2], L.op_params[4], fb, fs, ef, af, bf, bs);
    memcpy(r->op_params, L.op_params, sizeof(L.op_params)); // exactly the node the model uses

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, r);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (buf == nullptr) {
        ggml_backend_free(be);
        ggml_free(ctx);
        return false;
    }
    std::vector<float> a_data((size_t) d * n_head * n_off);
    for (int32_t j = 0; j < n_off; ++j) {
        memcpy(a_data.data() + (size_t) j * d * n_head, mean.data(), (size_t) d * n_head * sizeof(float));
    }
    std::vector<int32_t> pos_data(n_off);
    for (int32_t j = 0; j < n_off; ++j) { pos_data[j] = pos_q + offsets[j]; }
    ggml_backend_tensor_set(a, a_data.data(), 0, ggml_nbytes(a));
    ggml_backend_tensor_set(pos, pos_data.data(), 0, ggml_nbytes(pos));
    if (ff != nullptr) {
        ggml_backend_tensor_set(ff, ff_data.data(), 0, ggml_nbytes(ff));
    }

    const ggml_status st = ggml_backend_graph_compute(be, gf);
    std::vector<float> res((size_t) d * n_head * n_off);
    if (st == GGML_STATUS_SUCCESS) {
        ggml_backend_tensor_get(r, res.data(), 0, ggml_nbytes(r));
    }
    ggml_backend_buffer_free(buf);
    ggml_backend_free(be);
    if (st != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        return false;
    }

    out.assign((size_t) n_head * d, 0.0f);
    const float inv = 1.0f / n_off;
    for (int32_t j = 0; j < n_off; ++j) {
        const float * src = res.data() + (size_t) j * d * n_head;
        for (size_t i = 0; i < (size_t) n_head * d; ++i) {
            out[i] += src[i] * inv;
        }
    }
    ggml_free(ctx);
    return true;
}

//
// compression
//

int32_t llama_triattn::compress(llama_memory_i * mem, llama_seq_id seq_id) {
    if (params.budget <= 0 || mem == nullptr) {
        return 0;
    }
    llama_kv_cache * kv = base_cache(mem);
    if (kv == nullptr) {
        return -1;
    }

    const llama_kv_cells & cells = kv->get_cells(seq_id);

    struct entry { llama_pos pos; uint32_t cell; };
    std::vector<entry> toks;
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.is_empty(i) && cells.seq_has(i, seq_id)) {
            toks.push_back({ cells.pos_get(i), i });
        }
    }
    std::sort(toks.begin(), toks.end(), [](const entry & x, const entry & y) { return x.pos < y.pos; });

    const int32_t n = (int32_t) toks.size();
    if (n <= params.budget + std::max(0, params.interval)) {
        return 0;
    }

    int32_t n_sink   = std::min(params.n_sink,   params.budget / 8);
    int32_t n_recent = std::min(params.n_recent, params.budget / 2);
    n_sink   = std::max(0, n_sink);
    n_recent = std::max(0, n_recent);

    const int32_t lo = n_sink, hi = n - n_recent;            // candidates: sorted indices [lo, hi)
    const int32_t n_cand = hi - lo;
    const int32_t keep   = std::max(0, params.budget - n_sink - n_recent);
    if (n_cand <= 0 || keep >= n_cand) {
        return 0;
    }

    // score the candidates; higher = keep
    std::vector<float> score(n_cand, 0.0f);
    bool scored = false;

    if (params.mode == LLAMA_TRIATTN_MODE_RANDOM) {
        std::mt19937 rng(1234 + (uint32_t) n_rounds);
        for (auto & s : score) { s = (float) (rng() & 0xFFFFFF); }
        scored = true;
    } else if (params.mode == LLAMA_TRIATTN_MODE_RECENT) {
        for (int32_t c = 0; c < n_cand; ++c) { score[c] = (float) c; } // newer = higher
        scored = true;
    } else if (supports(mem)) {
        const llama_hparams & hp = model.hparams;
        const int32_t pos_q = toks.back().pos + 1;
        const std::vector<uint32_t> ids = kv->get_layer_ids();

        const float lambda = params.mode == LLAMA_TRIATTN_MODE_TRIG ? params.norm_weight : 0.0f;
        const uint32_t stream = kv->get_stream(seq_id);

        std::vector<std::vector<float>> best(std::max(1, n_threads), std::vector<float>(n_cand, -INFINITY));
        std::vector<int> used(best.size(), 0);

        auto work = [&](int tid) {
            std::vector<float> Q, coef, kf, kn, s;
            for (size_t li = tid; li < ids.size(); li += best.size()) {
                const int il = (int) ids[li];
                const layer_stats & L = layers[il];
                const int32_t d = (int32_t) hp.n_embd_head_k(il);
                const int32_t n_head = (int32_t) hp.n_head(il), n_kv = (int32_t) hp.n_head_kv(il);
                if (!L.seen || L.d != d || L.n_head != n_head || n_kv <= 0 || n_head % n_kv != 0) {
                    continue;
                }
                if (!virtual_query(il, pos_q, Q, coef)) {
                    continue;
                }
                const int32_t G = n_head / n_kv, half = L.n_dims / 2;

                const ggml_tensor * K = kv->get_k_storage(il);
                const size_t row_bytes = K->nb[1];
                const size_t row_f = (size_t) n_kv * d;
                const bool host = K->buffer != nullptr && ggml_backend_buffer_is_host(K->buffer);
                const ggml_type_traits * tr = ggml_get_type_traits(K->type);

                // K rows of the candidates, as float
                kf.resize((size_t) n_cand * row_f);
                std::vector<uint8_t> raw(row_bytes);
                for (int32_t c = 0; c < n_cand; ++c) {
                    const size_t off = (size_t) stream * K->nb[2] + (size_t) toks[lo + c].cell * K->nb[1];
                    const void * src;
                    if (host) {
                        src = (const char *) K->data + off;
                    } else {
                        ggml_backend_tensor_get(K, raw.data(), off, row_bytes);
                        src = raw.data();
                    }
                    float * dst = kf.data() + (size_t) c * row_f;
                    if (K->type == GGML_TYPE_F32) {
                        memcpy(dst, src, row_f * sizeof(float));
                    } else if (tr != nullptr && tr->to_float != nullptr) {
                        tr->to_float(src, dst, (int64_t) row_f);
                    } else {
                        std::fill(dst, dst + row_f, 0.0f);
                    }
                }

                s.resize(n_cand);
                kn.resize((size_t) n_cand * half);
                for (int32_t g = 0; g < n_kv; ++g) {
                    if (lambda != 0.0f) {
                        for (int32_t c = 0; c < n_cand; ++c) {
                            const float * k = kf.data() + (size_t) c * row_f + (size_t) g * d;
                            for (int32_t f = 0; f < half; ++f) {
                                const int32_t i0 = L.neox ? f : 2 * f;
                                const int32_t i1 = L.neox ? f + half : 2 * f + 1;
                                kn[(size_t) c * half + f] = std::sqrt(k[i0] * k[i0] + k[i1] * k[i1]);
                            }
                        }
                    }
                    for (int32_t gi = 0; gi < G; ++gi) {
                        const int32_t h = g * G + gi;
                        const float * q  = Q.data() + (size_t) h * d;
                        const float * cf = coef.data() + (size_t) h * half;
                        double mu = 0.0, m2 = 0.0;
                        for (int32_t c = 0; c < n_cand; ++c) {
                            const float * k = kf.data() + (size_t) c * row_f + (size_t) g * d;
                            float acc = 0.0f;
                            for (int32_t i = 0; i < d; ++i) { acc += q[i] * k[i]; }
                            if (lambda != 0.0f) {
                                const float * kb = kn.data() + (size_t) c * half;
                                float an = 0.0f;
                                for (int32_t f = 0; f < half; ++f) { an += cf[f] * kb[f]; }
                                acc += lambda * an;
                            }
                            s[c] = acc;
                            mu += acc;
                            m2 += (double) acc * acc;
                        }
                        mu /= n_cand;
                        const double var = std::max(1e-12, m2 / n_cand - mu * mu);
                        const float inv = (float) (1.0 / std::sqrt(var));
                        std::vector<float> & b = best[tid];
                        for (int32_t c = 0; c < n_cand; ++c) {
                            const float z = ((float) s[c] - (float) mu) * inv;
                            if (z > b[c]) { b[c] = z; }
                        }
                        used[tid] = 1;
                    }
                }
            }
        };

        if (best.size() > 1) {
            std::vector<std::thread> pool;
            for (size_t t = 1; t < best.size(); ++t) { pool.emplace_back(work, (int) t); }
            work(0);
            for (auto & th : pool) { th.join(); }
        } else {
            work(0);
        }

        bool any = false;
        for (size_t t = 0; t < best.size(); ++t) {
            if (!used[t]) { continue; }
            any = true;
            for (int32_t c = 0; c < n_cand; ++c) { score[c] = std::max(score[c] == 0.0f && !scored ? -INFINITY : score[c], best[t][c]); }
            scored = true;
        }
        if (!any) { scored = false; }
    }

    if (!scored) {
        // no usable statistics (not the CPU backend, or too few queries seen): sinks + recency
        if (!warned_fallback) {
            LLAMA_LOG_WARN("%s: no query statistics available, falling back to sink + recent-token eviction\n", __func__);
            warned_fallback = true;
        }
        for (int32_t c = 0; c < n_cand; ++c) { score[c] = (float) c; }
    }

    // keep the `keep` best candidates, evict the rest
    std::vector<int32_t> order(n_cand);
    std::iota(order.begin(), order.end(), 0);
    std::nth_element(order.begin(), order.begin() + keep, order.end(), [&](int32_t x, int32_t y) { return score[x] > score[y]; });
    std::vector<char> evict(n, 0);
    for (int32_t i = keep; i < n_cand; ++i) {
        evict[lo + order[i]] = 1;
    }

    int32_t n_ev = 0;
    for (int32_t i = 0; i < n;) {
        if (!evict[i]) { ++i; continue; }
        int32_t j = i;
        while (j + 1 < n && evict[j + 1]) { ++j; }
        kv->seq_rm(seq_id, toks[i].pos, toks[j].pos + 1); // the base cache only: sliding-window layers keep their own window
        n_ev += j - i + 1;
        i = j + 1;
    }

    n_rounds++;
    evicted_total += n_ev;
    LLAMA_LOG_DEBUG("%s: seq %d: %d -> %d tokens (evicted %d, pos_q %d)\n", __func__, (int) seq_id, n, n - n_ev, n_ev, (int) toks.back().pos + 1);
    return n_ev;
}
