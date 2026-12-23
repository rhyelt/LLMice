#pragma once

// TriAttention KV compression, see llama_triattn_params in llama.h.
//
// Score of a cached key k (post-RoPE, as stored) for the next query position p:
//     S(k) = k . Q*  +  w * sum_f (E|q_f| - |E q_f|) * |k_f|
// where Q* = mean over offsets d in D of RoPE_{p+d}(E[q]) is the running mean of the layer's pre-RoPE queries, rotated
// to the future positions with the model's own RoPE op. The first term equals the paper's trigonometric series
// sum_f |E q_f||k_f| cos(w_f (p+d-p_k) + phi_f) averaged over D, as one dot product per key, and the second is its
// norm term. The query statistics are accumulated online from the CPU RoPE op, so there is no calibration step.

#include "llama.h"

#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cstdint>
#include <vector>

struct ggml_tensor;
struct llama_model;
struct llama_memory_i;
class  llama_kv_cache;

class llama_triattn {
public:
    llama_triattn(const llama_model & model, const llama_triattn_params & params, int n_threads);

    const llama_triattn_params & get_params() const { return params; }

    // true if the memory can be compressed: a plain or iSWA unified KV cache with unrotated float keys
    static llama_kv_cache * base_cache(llama_memory_i * mem);
    bool supports(llama_memory_i * mem) const;

    // the observer of the CPU RoPE op; installed around a graph compute
    void install();
    void uninstall();

private:
    using set_tap_fn = void (*)(ggml_cpu_rope_tap_t, void *);
    set_tap_fn set_tap = nullptr; // resolved once, not looked up in the backend registry at every graph compute
    bool       set_tap_resolved = false;
    void       set_tap_to(ggml_cpu_rope_tap_t fn, void * user_data);

public:

    // evict tokens of seq_id down to the budget; returns the number evicted (0 if under the limit)
    int32_t compress(llama_memory_i * mem, llama_seq_id seq_id);

    int64_t n_evicted() const { return evicted_total; }

private:
    struct layer_stats {
        bool     seen = false;
        bool     bad  = false; // M-RoPE or an unexpected layout: not scored
        int32_t  d = 0, n_head = 0, n_dims = 0;
        bool     neox = false;
        int32_t  op_params[16] = {};
        const ggml_tensor * freq_factors = nullptr;
        double   weight = 0.0;          // decayed number of observed queries
        std::vector<double> sum_q;      // [n_head * d]        decayed sum of pre-RoPE queries
        std::vector<double> fast_q;     // [n_head * d]        fast-decaying sum of the newest queries
        double   fast_weight = 0.0;
        std::vector<double> sum_norm;   // [n_head * n_dims/2] decayed sum of the band norms |q_f|
    };

    static void tap(void * user_data, const ggml_tensor * rope);
    void observe(int il, const ggml_tensor * rope);

    // virtual query of every head of layer il, [n_head * d]; empty if the layer has no usable statistics
    // `be` is a CPU backend owned by the caller (one per thread, made once per compression)
    bool virtual_query(int il, int32_t pos_q, ggml_backend_t be, std::vector<float> & out, std::vector<float> & coef) const;

    const llama_model & model;
    llama_triattn_params params;
    int n_threads;

    std::vector<layer_stats> layers;
    int64_t evicted_total = 0;
    int64_t n_rounds      = 0;
    bool    warned_fallback = false;
};
