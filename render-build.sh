#!/usr/bin/env bash
# Native Render build: zxing-cpp's C++ core needs cmake + a C++ compiler.
#
# The full DataMatrix detector in zxing-cpp uses C++20 coroutines, which some
# older GCC releases fail to compile. So the build tries, in order:
#   1. default compiler with coroutines   (full DataMatrix detection)
#   2. clang, if installed, with coroutines
#   3. default compiler, -fno-coroutines  (always builds; simpler DataMatrix detector)
set -uo pipefail

# If the build machine has no cmake, fetch the official Kitware binary.
if ! command -v cmake >/dev/null 2>&1; then
  CMAKE_VER=3.31.6
  DIR="$PWD/.tools/cmake-${CMAKE_VER}-linux-x86_64"
  if [ ! -x "$DIR/bin/cmake" ]; then
    mkdir -p .tools
    curl -fsSL "https://github.com/Kitware/CMake/releases/download/v${CMAKE_VER}/cmake-${CMAKE_VER}-linux-x86_64.tar.gz" | tar -xz -C .tools || exit 1
  fi
  export PATH="$DIR/bin:$PATH"
fi

echo "==> C++ compiler: $(c++ --version 2>/dev/null | head -n1)"

build() {
  cargo clean --release -p zxing-cpp >/dev/null 2>&1 || true
  cargo build --release --locked
}

echo "==> [1/3] building with C++ coroutines (full DataMatrix detector)"
if build; then
  echo "==> build OK: default compiler, full DataMatrix detector"
  exit 0
fi

if command -v clang++ >/dev/null 2>&1; then
  echo "==> [2/3] retrying with clang: $(clang++ --version | head -n1)"
  if CC=clang CXX=clang++ build; then
    echo "==> build OK: clang, full DataMatrix detector"
    exit 0
  fi
else
  echo "==> [2/3] clang++ not installed, skipping"
fi

echo "==> [3/3] retrying without C++ coroutines (simpler DataMatrix detector)"
if CXXFLAGS="${CXXFLAGS:-} -fno-coroutines" build; then
  echo "==> build OK: no coroutines, simpler DataMatrix detector"
  exit 0
fi

echo "==> build FAILED"
exit 1
