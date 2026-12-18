#!/usr/bin/env bash
# Custom native Ampere (sm_86) llama.cpp build script for Jarvis.
#
# Tuned for:
#   - GPU 0: NVIDIA GeForce RTX 3060 12 GB (Ampere sm_86, 360 GB/s)
#   - CPU:   AMD Ryzen 5 3500X (6 cores, AVX2)
#
# Compiles llama.cpp's hand-tuned Ampere sm_86 FlashAttention + MMQ CUDA
# kernels (including quantized KV cache FA via GGML_CUDA_FA_ALL_QUANTS=ON and
# CUDA Graphs via GGML_CUDA_GRAPHS=ON) and installs a standalone llama-server
# binary into ~/.local/bin/llama-server.

set -euo pipefail

LLAMA_CPP_REF="${LLAMA_CPP_REF:-b13415}"
SRC_DIR="${LLAMA_SRC_DIR:-$HOME/.cache/jarvis/llama.cpp}"
BUILD_DIR="${SRC_DIR}/build-rtx3060"
INSTALL_DIR="${INSTALL_DIR:-$HOME/.local/bin}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 6)}"

for cmd in git cmake nvcc; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "ERROR: Required tool '$cmd' not found in PATH." >&2
        echo "On Arch / Omarchy install with:" >&2
        echo "  sudo pacman -S --needed base-devel cmake git cuda" >&2
        exit 1
    fi
done

echo "==> Target: NVIDIA RTX 3060 (Ampere sm_86) + native CPU (${JOBS} jobs)"
echo "==> Ref:    ${LLAMA_CPP_REF}"
echo "==> Source: ${SRC_DIR}"
echo "==> Output: ${INSTALL_DIR}/llama-server"

mkdir -p "$(dirname "$SRC_DIR")" "$INSTALL_DIR"

if [ -d "${SRC_DIR}/.git" ]; then
    echo "==> Fetching pinned llama.cpp ref (${LLAMA_CPP_REF})..."
    git -C "$SRC_DIR" fetch --depth 1 origin "$LLAMA_CPP_REF"
    git -C "$SRC_DIR" checkout --detach FETCH_HEAD
else
    echo "==> Cloning ggml-org/llama.cpp at pinned ref (${LLAMA_CPP_REF})..."
    git clone --depth 1 --branch "$LLAMA_CPP_REF" https://github.com/ggml-org/llama.cpp.git "$SRC_DIR"
fi

echo "==> Configuring CMake for Ampere sm_86..."
cmake -S "$SRC_DIR" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DGGML_CUDA_FA_ALL_QUANTS=ON \
    -DGGML_CUDA_GRAPHS=ON \
    -DGGML_NATIVE=ON \
    -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF

echo "==> Building llama-server (-j${JOBS})..."
cmake --build "$BUILD_DIR" --config Release --target llama-server -j "${JOBS}"

SERVER_BIN="${BUILD_DIR}/bin/llama-server"
if [ ! -x "$SERVER_BIN" ]; then
    echo "ERROR: Expected built binary not found at ${SERVER_BIN}" >&2
    exit 1
fi

install -Dm755 "$SERVER_BIN" "${INSTALL_DIR}/llama-server"

echo ""
echo "==> Installed: ${INSTALL_DIR}/llama-server"
"${INSTALL_DIR}/llama-server" --version || true
echo ""
echo "Next steps:"
echo "  1. Download Qwen3.5-9B GGUF + mmproj:"
echo "       uv run jarvis grounder-setup --download"
echo "  2. Verify readiness:"
echo "       uv run jarvis doctor"
echo "  (Ensure ${INSTALL_DIR} is in your PATH, though jarvis also checks it automatically.)"
