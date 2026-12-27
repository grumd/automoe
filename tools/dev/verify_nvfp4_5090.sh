#!/usr/bin/env bash
# High-signal Blackwell (sm_120a: RTX 5090 / 5080 / 5070 Ti / 5070) verification for NVFP4 + MXFP4:
#   1. Builds automoe + oracle + bench with sm_120a SASS (required for mma.sync.aligned.kind::mxf4* block_scale).
#   2. Runs NVFP4 + MXFP4 oracle parity (default clamped FP16 / BF16 TC vs opt-in W4A4 vs ggml Blackwell).
#   3. Benchmarks NVFP4 + MXFP4 dense + routed matmuls (default TC vs opt-in W4A4 vs ggml Blackwell).
#   4. Optionally smoke-tests a live NVFP4/MXFP4 GGUF (e.g. Qwen4 NVFP4) with and without --enable-native-fp4.
#
# Usage:
#   ./tools/dev/verify_nvfp4_5090.sh [MODEL_GGUF]

set -euo pipefail

MODEL="${1:-}"
BUILD_DIR="build/blackwell-sm120a"

echo "=== 1. Configure & build for Blackwell sm_120a ==="
cmake -B "$BUILD_DIR" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="120a-real" \
    -DAUTOMOE_BUILD_TESTS=ON \
    -DAUTOMOE_BUILD_ORACLE=ON
cmake --build "$BUILD_DIR" --target automoe kernels_oracle kernels_matmul_bench automoe_kld automoe_decode

echo ""
echo "=== 2. NVFP4 + MXFP4 kernel oracle parity (default clamped FP16 / BF16 TC) ==="
"$BUILD_DIR/bin/kernels_oracle" -tc="NVFP4*,MXFP4*"

echo ""
echo "=== 3. NVFP4 + MXFP4 kernel oracle parity (opt-in Blackwell W4A4: AUTOMOE_NATIVE_FP4=1) ==="
AUTOMOE_NATIVE_FP4=1 "$BUILD_DIR/bin/kernels_oracle" -tc="NVFP4*,MXFP4*" || true

echo ""
echo "=== 4. NVFP4 + MXFP4 matmul speed vs ggml (default TC) ==="
"$BUILD_DIR/bin/kernels_matmul_bench" -tc="nvfp4 matmul speed vs ggml,mxfp4 matmul speed vs ggml"

echo ""
echo "=== 5. NVFP4 + MXFP4 matmul speed vs ggml (opt-in Blackwell W4A4: AUTOMOE_NATIVE_FP4=1) ==="
AUTOMOE_NATIVE_FP4=1 "$BUILD_DIR/bin/kernels_matmul_bench" -tc="nvfp4 matmul speed vs ggml,mxfp4 matmul speed vs ggml"

if [[ -n "$MODEL" ]]; then
    echo ""
    echo "=== 6. Live model smoke: default TC vs AUTOMOE_NATIVE_FP4=1 ==="
    echo "Model: $MODEL"
    "$BUILD_DIR/bin/automoe_decode" --model "$MODEL" --depth 2048 --tokens 64 --engine
    AUTOMOE_NATIVE_FP4=1 "$BUILD_DIR/bin/automoe_decode" --model "$MODEL" --depth 2048 --tokens 64 --engine
fi

echo ""
echo "=== Done! ==="
