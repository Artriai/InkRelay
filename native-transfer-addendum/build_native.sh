#!/bin/bash
set -euo pipefail
base="$(realpath "$(dirname "$0")/native-prereq")"
r="$base/debian/root"
export PYTHONPATH="$base/tools"
export PATH="$base/tools/bin:$PATH"
export LD_LIBRARY_PATH="$r/usr/lib/x86_64-linux-gnu"
export LIBRARY_PATH="$r/usr/lib/x86_64-linux-gnu"
export PKG_CONFIG_PATH="$r/usr/lib/x86_64-linux-gnu/pkgconfig:$r/usr/share/pkgconfig"
export PKG_CONFIG_SYSROOT_DIR="$r"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
cm="$base/tools/cmake/data/bin/cmake"
source="$base/villa-subset/vc_reader"
out="$base/build-cpu"
"$cm" -S "$source" -B "$out" -G Ninja \
    "-DCMAKE_MAKE_PROGRAM=$base/tools/bin/ninja" \
    "-DCMAKE_INSTALL_PREFIX=$base/native-install" \
    "-DCMAKE_PREFIX_PATH=$r/usr;$base/tools/nanobind/cmake" \
    "-DCMAKE_INCLUDE_PATH=$r/usr/include;$r/usr/include/x86_64-linux-gnu" \
    "-DCMAKE_LIBRARY_PATH=$r/usr/lib/x86_64-linux-gnu" \
    "-DCURL_LIBRARY=/usr/lib/x86_64-linux-gnu/libcurl.so" \
    "-DCURL_INCLUDE_DIR=/usr/include/x86_64-linux-gnu" \
    "-DCMAKE_BUILD_TYPE=Release" \
    "-DCMAKE_C_FLAGS_RELEASE=-O1 -DNDEBUG" \
    "-DCMAKE_CXX_FLAGS_RELEASE=-O1 -DNDEBUG" \
    "-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF" \
    "-DPython_EXECUTABLE=$(command -v python)" \
    "-DVC_READER_BUILD_READER=ON" \
    "-DVC_READER_BUILD_PYTHON=ON" \
    "-DVC_READER_ENABLE_CUDA=OFF" \
    "-DVC_READER_BUILD_NATIVE_TESTS=OFF" \
    "-DFETCHCONTENT_SOURCE_DIR_VC_DELTA3D=$base/vc-delta3d"
"$cm" --build "$out" --parallel 2
"$cm" --install "$out"
cp -an "$source/src/vc_reader/." "$base/native-install/vc_reader/"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$base/native-install:$base/tools" python - <<'PY'
import vc_reader
from vc_reader import _reader,_transforms
print("Official native import:",_reader.__file__,_transforms.__file__)
PY

