#!/bin/bash
# Opt-in build bootstrap for the exact private compatibility evidence. Linux x86-64.
set -euo pipefail
cd "$(dirname "$0")"
if [ "$#" != 1 ] || [ "$1" != "--fetch-sources" ]; then
  printf 'This action makes bounded public source and dependency downloads.\nUse: bash prepare_native.sh --fetch-sources\n' >&2
  exit 2
fi
export GIT_TERMINAL_PROMPT=0
export CUDA_VISIBLE_DEVICES=""
if [ -e native-prereq ]; then
  echo "Use a fresh destination; native-prereq already exists" >&2
  exit 3
fi
mkdir -p native-prereq/tools native-prereq/debian/root
python fetch_debian_locked.py --lock debian-lock.json --out native-prereq/debian
uv --no-cache pip install --link-mode copy --target native-prereq/tools --no-deps \
  'cmake==3.31.10' 'ninja==1.13.0' 'nanobind==2.12.0'
p=native-prereq/villa-subset
mkdir "$p"
git -C "$p" init --quiet
git -C "$p" config core.hooksPath /dev/null
git -C "$p" remote add origin https://github.com/ScrollPrize/villa.git
git -C "$p" config remote.origin.promisor true
git -C "$p" config remote.origin.partialclonefilter blob:none
git -C "$p" sparse-checkout init --no-cone
git -C "$p" sparse-checkout set --no-cone \
  '/vc_reader/*' '!/vc_reader/tests/' '!/vc_reader/benchmarks/' '!/vc_reader/examples/' '/LICENSE' \
  '/vesuvius/src/vesuvius/ink_detection/config.py' '/vesuvius/src/vesuvius/ink_detection/types.py' \
  '/vesuvius/src/vesuvius/ink_detection/volume_io.py' '/vesuvius/src/vesuvius/ink_detection/data/*' \
  '/vesuvius/src/vesuvius/models/augmentation/pipelines/*' '/vesuvius/src/vesuvius/models/augmentation/__init__.py' \
  '/vesuvius/src/vesuvius/tifxyz_label_transfer/*'
pin=3f7e0de539003b2391d99851cb9a84391cb2dbb9
git -C "$p" -c http.version=HTTP/1.1 fetch --no-tags --depth 1 --filter=blob:none origin "$pin"
git -C "$p" checkout --quiet --detach FETCH_HEAD
test "$(git -C "$p" rev-parse HEAD)" = "$pin"
p=native-prereq/vc-delta3d
git -c http.version=HTTP/1.1 clone --quiet --depth 1 --branch v0.3.2 --single-branch \
  --config core.hooksPath=/dev/null https://github.com/ScrollPrize/vc-delta3d.git "$p"
test "$(git -C "$p" rev-parse HEAD)" = "427248122a088bad7d5b1209ea55c311de3378bb"
printf 'Verified exact upstream checkouts and local dependency prefix.\n'

