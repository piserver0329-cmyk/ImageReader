#!/usr/bin/env bash
# Native Render build: zxing-cpp's C++ core needs cmake + a C++ compiler.
# If the build machine has no cmake, fetch the official Kitware binary.
set -euo pipefail
if ! command -v cmake >/dev/null 2>&1; then
  CMAKE_VER=3.31.6
  DIR="$PWD/.tools/cmake-${CMAKE_VER}-linux-x86_64"
  if [ ! -x "$DIR/bin/cmake" ]; then
    mkdir -p .tools
    curl -fsSL "https://github.com/Kitware/CMake/releases/download/v${CMAKE_VER}/cmake-${CMAKE_VER}-linux-x86_64.tar.gz" | tar -xz -C .tools
  fi
  export PATH="$DIR/bin:$PATH"
fi
cargo build --release --locked
