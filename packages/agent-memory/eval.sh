#!/usr/bin/env bash
# Scores a v2 writer model (structured semantic/episodic ops into an SQLite store) on one published eval seed: serves it with vLLM on this GPU, then runs the eval on the seed's
# 8 worlds and their teacher transcripts in eval-data/. Run it in Halo's vLLM image (public.ecr.aws/whitecircle/halo:
# vllm-0.32.0-1.3.0) from any directory:
#   bash packages/agent-memory/eval.sh <seed 0|1|2> [<LoRA adapter dir>]
# The reader is Qwen4-35B-A3B on OpenRouter pinned to PrimeIntellect (OPENROUTER_API_KEY), or the OpenAI-compatible
# server at READER_URL serving Qwen/Qwen4-35B-A3B-FP8 (for example from the vllm/vllm-openai:qwen4 image).
# WRITER_MODEL overrides the base model; OUT (default /tmp/agent-memory-eval) receives the report and the server log.
set -euo pipefail
seed="$1"
adapter="${2:-}"
model="${WRITER_MODEL:-mistralai/Ministral-3-8B-Instruct-2512-BF16}"
here="$(cd "$(dirname "$0")" && pwd)"
out="${OUT:-/tmp/agent-memory-eval}"
mkdir -p "$out"

serve=(vllm serve "$model" --config-format hf --load-format hf --tokenizer-mode hf --max-model-len 16384 --port 8000)
writer="$model"
if [ -n "$adapter" ]; then
  serve+=(--enable-lora --max-lora-rank 64 --lora-modules "memory=$adapter")
  writer=memory
fi
"${serve[@]}" > "$out/vllm-seed$seed.log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true' EXIT
until python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5)" 2>/dev/null; do
  if ! kill -0 "$server" 2>/dev/null; then tail -n 50 "$out/vllm-seed$seed.log"; exit 1; fi
  sleep 5
done

if [ -n "${READER_URL:-}" ]; then
  reader=(--reader-url "$READER_URL" --reader-model Qwen/Qwen4-35B-A3B-FP8)
else
  reader=(--reader-provider PrimeIntellect)
fi
cd "$here"
python3 -m agent_memory.v2.evaluate --writer-url http://127.0.0.1:8000/v1 --writer-model "$writer" --seed "$seed" \
  --worlds 8 --transcripts "eval-data/seed$seed" "${reader[@]}" --concurrency 16 --out "$out/eval-seed$seed.json"
