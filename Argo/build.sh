#!/usr/bin/env bash
# Default: C++ host tests only. CUDA modes build artifacts but do not run them.
set -euo pipefail
usage() {
  echo "Usage: bash Argo/build.sh [host|cuda|bindings]"
  echo "  host      C++17 tests only (default, no CUDA toolkit or GPU needed)"
  echo "  cuda      Native trainers and tests (CUDA toolkit required)"
  echo "  bindings  Also build the optional PEM16 and Vela shared libraries"
  echo "Overrides: ARGO_JOBS=2 ARGO_CUDA_ARCHS=86 ARGO_BUILD_DIR=<build path>"
}
if (( $# > 1 )); then usage >&2; exit 2; fi
mode=${1-host}
case "$mode" in
  -h|--help) usage; exit 0 ;;
  host) subdir=host; host=ON; bindings=OFF ;;
  cuda) subdir=linux; host=OFF; bindings=OFF ;;
  bindings) subdir=linux; host=OFF; bindings=ON ;;
  *) usage >&2; exit 2 ;;
esac
jobs=${ARGO_JOBS:-2}
if [[ ! $jobs =~ ^[1-9][0-9]*$ ]]; then echo "Invalid ARGO_JOBS" >&2; exit 2; fi
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
build=${ARGO_BUILD_DIR:-"$source_dir/build/$subdir"}
opts=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
      "-DARGO_HOST_ONLY=$host" "-DARGO_BUILD_BINDINGS=$bindings")
if [[ $mode != host ]]; then
  opts+=("-DCMAKE_CUDA_ARCHITECTURES=${ARGO_CUDA_ARCHS:-86}")
fi
cmake -S "$source_dir" -B "$build" "${opts[@]}"
cmake --build "$build" --parallel "$jobs"
if [[ $mode == host ]]; then
  ctest --test-dir "$build" -L "^host$" --output-on-failure --no-tests=error
else
  echo "Built $build/argo. No training or GPU tests were launched."
fi
