#!/usr/bin/env bash
# Optional Linux/WSL build. Uses an existing CUDA toolkit; installs no packages.
set -euo pipefail
module="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${CUDA_HOME:?Set CUDA_HOME to the existing CUDA toolkit root}"
: "${CUDA_ARCHS:?Set CUDA_ARCHS to the GPU architecture (e.g. 86)}"
source_dir="${1:-$module/build/libsgm/upstream}"
output="${2:-$module/build/libsgm}"
revision=5ec81dbd273007a004c545a6b08c6656eca27362
mkdir -p "$output"
if [[ ! -d "$source_dir/.git" ]]; then
    git clone --depth 1 --branch 3.1.0 https://github.com/fixstars/libSGM.git "$source_dir"
fi
[[ "$(git -C "$source_dir" rev-parse HEAD)" == "$revision" ]]
# libSGM 3.1 logs CUDA failures and continues. Build an isolated copy which
# propagates them to the adapter; the Python worker contains fatal failures.
compiled_source="$output/compiled-source"
mkdir -p "$compiled_source"
git -C "$source_dir" archive "$revision" | tar -x -C "$compiled_source"
patch -d "$compiled_source" -p1 < "$module/native/libsgm_cuda_errors.patch"
runtime="${CUDA_CUDART_LIBRARY:-$CUDA_HOME/lib/libcudart.so.13}"
if [[ ! -f "$runtime" ]]; then
    runtime="$CUDA_HOME/lib64/libcudart.so"
fi
[[ -f "$runtime" ]]
export PATH="$CUDA_HOME/bin:$PATH"
cmake --fresh -S "$compiled_source" -B "$output/cmake" \
    -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_HOME" \
    -DCUDA_ARCHS="$CUDA_ARCHS" -DCMAKE_BUILD_TYPE=Release -DLIBSGM_SHARED=ON \
    -DCUDA_CUDART="$runtime" -DCUDA_cudart_LIBRARY="$runtime" \
    -DCMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH=FALSE \
    -DCMAKE_MAKE_PROGRAM="$(command -v make)" -DCMAKE_C_COMPILER="$(command -v cc)" \
    -DCMAKE_CXX_COMPILER="$(command -v c++)"
cmake --build "$output/cmake" --parallel "${BUILD_JOBS:-2}"
c++ -std=c++17 -O3 -fPIC -shared "$module/native/libsgm_adapter.cpp" \
    -I "$compiled_source/include" -L "$output/cmake/src" -lsgm \
    -Wl,-rpath,'$ORIGIN/cmake/src' -o "$output/vision_libsgm.so"
printf 'VISION_STEREO_LIBSGM_LIBRARY=%s/vision_libsgm.so\n' "$(realpath "$output")"
