#!/usr/bin/env bash
# Validate HL-HexCore's FlashInfer-Bench solutions on a CUDA machine.
# Usage: ./validate.sh [path-to-flashinfer-trace-clone]
set -euo pipefail
cd "$(dirname "$0")"

TRACE_DIR="${1:-./flashinfer-trace}"
DEFS=(gqa_paged_decode_h32_kv8_d128_ps64 gqa_paged_decode_h32_kv8_d128_ps1)
SOLS=(hexcore_paged_decode hexcore_paged_decode_ps1)

echo "== 0/4 prerequisites"
python - <<'PY'
import torch, sys
if not torch.cuda.is_available():
    sys.exit("ERROR: no CUDA GPU visible to torch — run this on a GPU machine")
print("GPU:", torch.cuda.get_device_name(0))
PY
python -c "from hexcore.cuda import _hexcore_cuda; print('hexcore ext: OK')" || {
    echo "hexcore CUDA extension missing — pip install 'hl-hexcore[cuda]'"; exit 1; }

echo "== 1/4 flashinfer-bench"
python -c "import flashinfer_bench, safetensors" 2>/dev/null || \
    pip install -q flashinfer-bench safetensors

echo "== 2/4 trace dataset at $TRACE_DIR"
if [ ! -d "$TRACE_DIR" ]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone -q --depth 1 \
        https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace "$TRACE_DIR"
fi
# fetch workload tensors for just our two definitions
if command -v git-lfs >/dev/null 2>&1; then
    git -C "$TRACE_DIR" lfs pull \
        --include="blob/workloads/gqa_paged/gqa_paged_decode_h32_kv8_d128_ps64/*,blob/workloads/gqa_paged/gqa_paged_decode_h32_kv8_d128_ps1/*"
else
    echo "WARNING: git-lfs not found — workload tensors may still be pointers"
fi

echo "== 3/4 install our solutions"
rm -rf "$TRACE_DIR/solutions/happylite-hexcore"
mkdir -p "$TRACE_DIR/solutions"
cp -r solutions/happylite-hexcore "$TRACE_DIR/solutions/"

echo "== 4/4 run benchmark (our definitions x our solutions only)"
flashinfer-bench run --local "$TRACE_DIR" \
    --definitions "${DEFS[@]}" \
    --solutions "${SOLS[@]}" \
    --save-results

echo
echo "== summary"
flashinfer-bench report summary --local "$TRACE_DIR" || true
