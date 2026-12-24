#pragma once

// Weight streaming for models that do not fit in RAM (llmice).
//
// A decode step reads every layer once, in order. With the plain page cache this is the worst case for LRU: when
// the weights are larger than the available RAM, the pages evicted are exactly the ones the next token needs first, so
// every token rereads the whole model through 4 KiB page faults. This keeps a fixed share of the layers resident,
// reads the rest ahead of the compute through a small window, and gives each streamed layer back as soon as it is
// done, so the resident size stays under the limit and each token reads only the streamed share from disk.
//
// For MoE layers it works on experts: the router output is known before the expert matmuls, so the selected experts
// of the layer are requested (all three projections at once, to overlap the I/O). Which ones stay resident is left to
// the kernel's LRU: releasing them by age was measured 2.9x slower.
//
// Everything runs from a hook that ggml-cpu calls before each node (installed only while a graph computes) and a
// single background thread that issues the madvise calls. The weights stay plain mmap pages: nothing is copied.

#include <cstddef>
#include <cstdint>
#include <memory>

struct ggml_tensor;
struct llama_model;

class llama_stream {
public:
    // max_resident: bytes of weights allowed in RAM, or < 0 for what the system has available minus `overhead` (the
    // host memory the context already holds besides the weights: KV cache, compute buffers). Returns null if the
    // model fits, has no mmap'd weights, or the platform has no MADV_PAGEOUT.
    static std::unique_ptr<llama_stream> create(const llama_model & model, int64_t max_resident, int64_t overhead = 0);

    ~llama_stream();

    void install();
    void uninstall();

    size_t n_streamed_layers() const;

private:
    llama_stream();
    struct impl;
    std::unique_ptr<impl> pimpl;
};
