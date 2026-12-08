#!/usr/bin/env bash
# vLLM serving baseline on this GPU. Starts the server, benchmarks, tears down.
#   MODEL=meta-llama/Llama-3.2-3B-Instruct CTX=8192 N_PROMPTS=100 ./run_vllm.sh
set -euo pipefail

MODEL="${MODEL:-meta-llama/Llama-3.2-3B-Instruct}"
CTX="${CTX:-8192}"
N_PROMPTS="${N_PROMPTS:-100}"
PORT="${PORT:-8000}"
GPU_UTIL="${GPU_UTIL:-0.85}"

command -v vllm >/dev/null || { echo "pip install vllm first"; exit 1; }
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" \
    || { echo "no CUDA GPU"; exit 1; }

echo "== vLLM server: $MODEL  max-model-len=$CTX  port=$PORT"
vllm serve "$MODEL" \
    --max-model-len "$CTX" \
    --gpu-memory-utilization "$GPU_UTIL" \
    --port "$PORT" > /tmp/vllm_serve.log 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

echo "== waiting for server health"
for i in $(seq 1 120); do
    curl -sf "http://localhost:$PORT/health" >/dev/null && break
    kill -0 $SERVER_PID 2>/dev/null || { echo "server died — see /tmp/vllm_serve.log"; exit 1; }
    sleep 2
    [ "$i" = 120 ] && { echo "server never became healthy"; exit 1; }
done

echo "== vllm bench serve (random dataset, $N_PROMPTS prompts)"
mkdir -p results
vllm bench serve \
    --model "$MODEL" \
    --base-url "http://localhost:$PORT" \
    --dataset-name random \
    --num-prompts "$N_PROMPTS" \
    --random-input-len 512 \
    --random-output-len 128 \
    --max-concurrency 8 \
    2>&1 | tee "results/vllm_bench_ctx${CTX}.txt"

echo "== GPU memory snapshot during/after run" | tee -a "results/vllm_bench_ctx${CTX}.txt"
nvidia-smi >> "results/vllm_bench_ctx${CTX}.txt" || true

echo "done -> results/vllm_bench_ctx${CTX}.txt"
