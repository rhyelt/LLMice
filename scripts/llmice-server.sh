#!/bin/bash
# Launch llmice-server with the settings measured fastest on a 2-core/4-thread AVX2 laptop CPU.
# usage: scripts/llmice-server.sh MODEL.gguf [extra llama-server args]
set -e
DIR="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="${1:?usage: $0 MODEL.gguf [args]}"; shift
# ngram-mod: free speculative decoding, big win on code edits and repeated text, no cost otherwise
# prompt prefix caching is on by default in llama-server (cache_prompt)
exec "$DIR/build/bin/llmice-server" -m "$MODEL" -t "${LLMICE_THREADS:-4}" -c "${LLMICE_CTX:-4096}" \
    --spec-type ngram-mod --jinja "$@"
