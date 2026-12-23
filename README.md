# llmice.cpp

Performance-focused fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) by the ggml authors.

llmice.cpp is **not** the original project and is not affiliated with or endorsed by ggml-org. It tracks upstream and adds optimizations, starting with CPU kernels (AVX2/FMA) for low-end hardware.

- Upstream: https://github.com/ggml-org/llama.cpp
- Upstream README: [README.llama.cpp.md](README.llama.cpp.md)
- License: MIT, unchanged from upstream. See [LICENSE](LICENSE). Copyright (c) 2023-2026 The ggml authors.

Internal names (`llama_*` API, `llama-cli`, `GGML_*` options; the server binary is `llmice-server`) are kept from upstream so upstream merges stay easy.

## Build

```sh
cmake -B build -DGGML_NATIVE=ON
cmake --build build -j
```

Linux, macOS and Windows are supported. On Windows use `cmake -B build` and `cmake --build build --config Release -j`; allmice is built with `cargo build --release` in `allmice/` on all three. Platform differences in allmice live in `allmice/src/sys.rs`. Status: Linux is tested. The macOS and Windows paths (process lifetime through a job object or a parent-PID watcher, CPU topology, memory use, idle drop through `madvise` / `VirtualUnlock`) are written against the platform APIs and type-checked for `aarch64-apple-darwin` and `x86_64-pc-windows-gnu`, but have not been run on those systems. There the chat prompt reads a whole line (no first-keystroke wake), and `ALLMICE_IDLE_DROP` is untested.

## Sync with upstream

```sh
git fetch upstream && git merge upstream/master
```

## Changes from upstream

Tuned on an i5-7300U (2 cores, AVX2, no VNNI/AVX-512). All numbers are from `bench/` style A/B runs on qwen3.5:4b Q4_K_M.

- **No Q4_K repack on AVX2-only CPUs** (`ggml/src/ggml-cpu/repack.cpp`): the 8x8 repack gemm is spill-bound there. Prompt processing is 9-15% faster, decode about 4% slower. Set `LLMICE_Q4K_REPACK=1` to restore the upstream behavior.
- **Q4_K x Q8_K register-tiled kernel** (`ggml/src/ggml-cpu/llamafile/sgemm.cpp`, `tinyBLAS_Q4K_AVX2`): used for short and ragged batches (N=2..15, and N<40 that is not a multiple of 16). Q4_K N=8 goes from 62 to 111 GFLOPS, N=33 from 103 to 123.
- **Tiled matmul gating** (`ggml/src/ggml-cpu/tiled/tiled.cpp`): without VNNI the tiled path needs N>=16. It was slower than plain vec_dot at N=8..15.
- **Tiled AVX2 min-term** (`ggml/src/ggml-cpu/tiled/tiled-kernel.cpp`): the per-subblock `mins * bsums` product uses `madd_epi16` instead of `mullo_epi32` (2 uops on Intel). Exact, since both operands fit in int16; output is bit-identical. Q4_K at N=64 is 5-8% faster, N=256 1-4%.
- **Q4_K decode scale unpack** (`ggml/src/ggml-cpu/arch/x86/quants.c`): the AVX2 `ggml_vec_dot_q4_K_q8_K` unpacks scales and mins with vector ops instead of scalar masks plus a store/load round trip. Bit-identical output, about 1-3% faster on the DRAM-bound decode matmul.
- **Q4_1 / Q5_1 prompt kernel** (`tinyBLAS_Q1_AVX2` in `ggml/src/ggml-cpu/llamafile/sgemm.cpp`): x86 had no batched kernel for these two types and ran one `vec_dot` per output element. The new register-tiled kernel (2x3 tile, unsigned codes via `maddubs`, minimum term from the Q8_1 `s` field) is bit-identical to the old result on ragged shapes and 40-48% faster on prompts (qwen3.5:2b requantized: pp64 10.4 to 15.3 tok/s for Q4_1, 9.8 to 13.5 for Q5_1; 4096x4096 matmul at N=64: 43 to 61 GFLOPS).
- **Legacy-quant decode, two blocks per iteration** (`ggml_vec_dot_q4_0/q4_1/q5_0/q5_1`, AVX2): the loop was latency-bound on one FMA accumulator. A second accumulator gives Q4_1 decode +20% and Q4_0 +7% at the matmul level (Q5_0/Q5_1 +3%, their bit-expansion dominates). Float summation order changes, so results differ at the 1e-7 relative level (Q5_1 perplexity unchanged to four decimals).
- **IQ4_XS decode** (`ggml_vec_dot_iq4_xs_q8_K`, AVX2): both nibble halves are decoded in one 256-bit register (broadcast load, lane-wise shift, one shuffle) and the eight sub-block scales are built with vector ops (`pdep` where BMI2 exists). Integer math only, bit-identical, 25% faster at the matmul level, 19% on qwen3.5:2b decode (8.1 to 9.7 tok/s).
- **Quant types and what limits them** (4096x4096, 3 threads, decode): Q4_K, Q6_K, Q8_0, Q2_K and IQ4_XS sit near the DRAM floor (about 25 GB/s). Q3_K, Q5_K and the legacy Q4_1/Q5_x are within 1.3-2x of it. The grid-lookup types (IQ3_S, IQ3_XXS, IQ2_*, IQ1_*) are 3-5x off: with the grid lookup removed IQ3_S decode runs 3x faster, so the table lookups are the cost, and a gather instruction measured slower than the scalar loads on Kaby Lake. All of these load and run; the prompt path (tiled kernel) already covers K-quants and the IQ types.
- **Vulkan on pre-Xe Intel iGPUs** (HD/UHD Graphics, Gen9-Gen11): the mat-vec kernels now use 4 rows per workgroup and one-subgroup workgroups. Decode on an HD 620 (Mesa) is 16-19% faster for Q4_K_M models (1B and 2B) and about 8% for Q8_0, prompts are unchanged; all MUL_MAT backend tests for Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q4_K/Q6_K/IQ4_NL pass. Arc and Xe parts keep the upstream settings. This iGPU still decodes at about 14 tokens/s against about 28 for the CPU on the same 1B model (both are limited by the shared RAM), so the CPU remains the faster choice on this laptop. CUDA and Metal are unchanged: they could not be built or tested here.
- **Local API keys** (`allmice key new [NAME]`, `allmice key list`, `allmice key rm NAME`): no account and no remote service. `key new` prints a random key once (`am-` plus 64 hex digits) and stores only its SHA-256 in `~/.config/allmice/keys.json` (mode 0600; `%APPDATA%\allmice` on Windows, `~/Library/Application Support/allmice` on macOS). Paste the key into the API-key field of any client; it is accepted as `Authorization: Bearer KEY` or `X-Api-Key: KEY`. While no key exists the API is open as before, but when the server listens on a loopback address it refuses requests whose `Host` header is not a localhost name (403), which blocks DNS-rebinding pages. Once a key exists every request except `GET /` and `GET /api/version` needs one (401), keys are compared in constant time, and new or removed keys take effect without a restart. The `allmice` command line sends its own key (`ALLMICE_API_KEY`, or the `client.key` file created with the first key), so `allmice list` keeps working. The key list is read when the file changes; the engine process behind allmice is not covered, it only listens on a loopback port.
- **allmice input hardening**: model names, registry digests and request sizes are validated. Names may only contain letters, digits and `. _ - +` (a host may also have `:port`), so `/api/delete`, `/api/copy`, `/api/pull` and `/api/create` can no longer reach files outside the models directory; layer digests must be `sha256:` plus 64 hex digits; manifests are capped at 16 MiB. The HTTP server caps request bodies (`ALLMICE_MAX_BODY`, MiB, default 512, answered with 413), header lines and header counts, closes idle connections after 300 s and answers 503 beyond 256 open connections. Before this, one request with a huge `Content-Length` aborted the daemon on allocation, and a name such as `a/b/../../../x` could delete or overwrite files outside the store.
- **`allmice gguf FILE [--tensors] [--all] [--json]`**: dumps a GGUF file's metadata, a per-quantisation size summary and (with `--tensors`) every tensor, in Rust with no Python, numpy or tqdm. It reads only the header, so a 2.3 GB model takes 43 ms. It replaces `gguf_dump.py` for inspection; the HF-to-GGUF converter and the rest of `gguf-py` are unchanged (they are run once per model and are bound by reading and quantising the weights, not by Python overhead).
- **TriAttention KV compression** (`--triattn-budget N`, allmice `ALLMICE_TRIATTN=N`, off by default): keeps a conversation at about N cached tokens by evicting the keys future queries are least likely to attend to. It follows the idea of Mao et al., "Efficient Long Reasoning with Trigonometric KV Compression" (arXiv 2604.04921), with these changes:
  - No calibration file. The paper needs an offline pass per model to learn the mean pre-RoPE query of every head. Here the statistics are learned online: a hook on the CPU RoPE op (`ggml_cpu_set_rope_tap`) reads each layer's pre-RoPE queries as the model computes them, so any RoPE model works unmodified.
  - One dot product per key instead of 17 offsets x 64 bands of cosines. The mean query is rotated to the next position at each future offset (1, 2, 4, ... `max_offset`) with the model's own RoPE op and averaged, which equals the paper's trigonometric series; each cached key then costs a single dot product with that virtual query, plus the paper's norm term.
  - A second, fast-decaying mean of the newest queries is mixed in (`recent_mix`). The long-run mean cannot know what the current question is about; this one does, like SnapKV's observation window, learned online.
  - Sinks (`--triattn-sink`, 4) and the newest tokens (`--triattn-recent`, 64) are never evicted; the paper describes no protection. Scores are z-scored per query head and the maximum is taken over the heads of each GQA group.
  - Sliding-window layers are left alone (only the global-attention cache is compressed); quantized K caches, recurrent/hybrid models and M-RoPE layers are detected and skipped with a warning.
  - Servers drop a slot's prompt-cache reuse after it was compressed, since the cached tokens no longer match.
  - Checked on a 1B model (MiniCPM5, Q4_K_M, 4818-token prompt with one fact hidden near the start): full cache answers correctly; with a budget of 1500 tokens TriAttention still returns the exact passphrase and recency-only eviction does not. At a budget of 1000 the digits were lost. Quality at low budgets, speed and long reasoning traces have not been measured beyond that. On a single-stream CPU the benefit is KV memory and attention time at long context; the paper's throughput gains came from larger batches on a GPU.
- **`LLMICE_PROFILE=1`** (`ggml/src/ggml-cpu/ggml-cpu.c`): prints, at exit, per-op compute time and barrier wait from thread 0, plus GB/s per matmul weight type and shape. Off by default. Gemma 4 E4B decode: MUL_MAT 90%, all other ops about 4%, barrier wait about 4%.
- **Expert prefetch** (`LLMICE_MOE_PREFETCH`, default on): `mul_mat_id` asks the kernel to read every router-selected expert slice at once. Untested on a real MoE so far.
- **allmice chat screen**: `allmice run MODEL` prints `Loading...` (model, parameter count, quantization, size on disk), `Loaded!` (real load time, resident RAM, thread counts, context size), then `>>` prompts. `/stats` shows session speed and memory. `/exit` offloads the engine and prints the session summary (replies, tokens at tokens/s, memory freed) before `Goodbye!`.
- **Idle drop** (`--idle-drop-seconds N`, allmice `ALLMICE_IDLE_DROP=N`, default off): after N idle seconds the server pages the model weights out of RAM with `MADV_PAGEOUT` (clean pages are dropped, nothing is written) and clears the leftover page cache. The process, context and KV cache stay. When the next request arrives the weights are read back in one sequential pass. Gemma 4 E4B: 3.3 GB resident to 0.3 GB after 10 s, page cache 3.2 GB to 0, same output after waking, about 7-8 s extra on the first request after waking if nothing warns the server (SATA SSD floor, about 400 MB/s). **Wake hint:** `POST /wake` on the engine, `POST /api/wake {"model": ...}` on allmice, and the allmice chat screen sends it on your first keystroke, so the read-back (a background thread, 2 MiB `posix_fadvise` steps, because the kernel caps one call to a small window) overlaps with typing. With 10 s of typing the answer came back 1.2 s after Enter, with RAM at 0.3 GB while idle. Differs from upstream `--sleep-idle-seconds`, which frees the whole model and context and reloads from scratch.
- **Expert idle eviction** (`LLMICE_EXPERT_IDLE_S=N`, allmice `ALLMICE_EXPERT_IDLE=N`, default off): in `mul_mat_id`, an expert the router has not picked for N seconds is paged out of RAM and refaults on its next selection. Checked only for correctness (all 1514 `MUL_MAT_ID` backend tests pass with eviction forced on every 10 ms); not yet measured on a real MoE model.
- **Thread defaults from CPU topology** (allmice): decode uses physical cores + half (2c/4t: 3 threads), prompt processing uses all logical CPUs. About 20% less CPU time at the same decode speed. Override with `ALLMICE_THREADS` / `ALLMICE_THREADS_BATCH`.
- **Lazy tensor reads on by default in allmice** (`ALLMICE_LAZY`): lookup-only tables (for example Gemma 4 per-layer embeddings, 2.3 GB of 5.5 GB) are read per row instead of paged in whole. Same speed, 2.3 GB less RAM. Applies to any model that tags such tensors.
- **`scripts/llmice-server.sh`**: server launcher with `--spec-type ngram-mod` (about +50% decode on copy-heavy output such as code edits).
- Optional: requantize the tied token embedding / output matrix from Q6_K to Q4_K (saves 164 MB per token, about +4% decode, perplexity +0.8%). Use `llama-quantize --allow-requantize --tensor-type-file FILE` with every tensor pinned to its original type except `token_embd.weight`.

## allmice: Ollama-compatible CLI and daemon

`allmice` is a Rust program (`allmice/`, a few thousand lines, no async runtime) that replaces `ollama`, with the llmice engine underneath. Build it with `cargo build --release` inside `allmice/`; the binary is `allmice/target/release/allmice`.

```sh
cmake -B build -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release && cmake --build build -j --target llama-server
(cd allmice && cargo build --release)
ln -s "$PWD/allmice/target/release/allmice" ~/.local/bin/allmice      # optional
allmice serve                                          # same default port as Ollama: 127.0.0.1:11434
allmice run qwen3.5:4b "hello"                         # also: pull list ps stop show rm cp create (Modelfile)
```

- Same commands, same HTTP API (`/api/generate`, `/api/chat`, `/api/embed`, `/api/embeddings`, `/api/tags`, `/api/ps`, `/api/show`, `/api/pull`, `/api/create`, `/api/copy`, `/api/delete`, `/api/version`) and the OpenAI-style `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`. Streaming, `keep_alive`, `think`, `tools`, `format` (JSON and schema), `images` and `options` work as in Ollama.
- Same model store as Ollama (`~/.ollama/models`, or `ALLMICE_MODELS`), so existing models are reused with no re-download. `pull` talks to `registry.ollama.ai` and verifies sha256.
- Engine: one `llmice-server` per loaded model, started on demand and unloaded after `keep_alive` (default 5m). It uses the fork's CPU kernels, `ngram-mod` speculative decoding and prompt-prefix caching.
- Measured on qwen3.5:4b, same machine, unique prompts: prompt processing 12.7-16.3 t/s vs 6.0-7.4 t/s for Ollama (which ran on the iGPU), decode 4.9-6.5 t/s vs 2.6-2.8 t/s.
- Differences: `push` is not supported. Go-template `TEMPLATE` lines in a Modelfile are stored but not used, because the model's own GGUF chat template is applied. To run next to a running Ollama, set `ALLMICE_HOST=127.0.0.1:11435`.
- Environment: `ALLMICE_HOST`, `ALLMICE_MODELS`, `ALLMICE_ENGINE`, `ALLMICE_KEEP_ALIVE`, `ALLMICE_CTX` (default 4096), `ALLMICE_THREADS`, `ALLMICE_MAX_LOADED`, `ALLMICE_SPEC`. The `OLLAMA_*` equivalents are also read.
