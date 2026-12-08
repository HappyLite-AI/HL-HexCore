#!/usr/bin/env bash
# HL-HexCore decode kernel bench (the vLLM-comparable kernel side).
set -euo pipefail
cd "$(dirname "$0")/../.."

if [ ! -x build/bin/bench_paged_attention ]; then
    echo "== building"
    cmake -S . -B build
    cmake --build build -j "$(nproc)" --target bench_paged_attention
fi

mkdir -p benchmarks/vllm-vs-hexcore/results
echo "== bench_paged_attention (FP16/INT4 rows, batch 32/128, seqlen 512/2048, one layer)"
./build/bin/bench_paged_attention 2>&1 \
    | tee benchmarks/vllm-vs-hexcore/results/hexcore_kernel_bench.txt

echo
echo "== device + driver"
nvidia-smi | tee -a benchmarks/vllm-vs-hexcore/results/hexcore_kernel_bench.txt

echo "done -> benchmarks/vllm-vs-hexcore/results/hexcore_kernel_bench.txt"
