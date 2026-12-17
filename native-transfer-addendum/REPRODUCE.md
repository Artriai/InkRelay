# Reproducing the private evidence

Test platform: x86-64 Debian 13.7, G++ 14.2.0 (Debian 14.2.0-19), CPython 3.12.16, PyTorch 2.12.1+CPU, NumPy 2.3.5, SciPy 1.17.0, Zarr 3.4.2, CMake 3.31.10, Ninja 1.13.0, nanobind 2.12.0. No GPU was available. C/C++ Release build at `-O1 -DNDEBUG`, two build jobs, no LTO, `VC_READER_ENABLE_CUDA=OFF`. Source code was not edited.

## 1. Verify the small bundled outputs and replay CT scores

Place the three extracted directories side-by-side: `InkRelay` (v1.0), `InkRelay-T2-Field-Pack`, and this directory. Run the commands below from the addendum. Use its Python environment or the versions in the supplied locks. No native compilation or data download is necessary for these two rechecks if those Python packages are installed.

```bash
sha256sum -c SHA256SUMS.txt
.venv/bin/python verify_export_digest.py --exports evidence/zarr \
  --sparse-report evidence/sparse-report.json \
  --direct-official evidence/crop-equivalence.json
OPENBLAS_NUM_THREADS=1 .venv/bin/python replay_native_compare.py \
  --inkrelay ../InkRelay --comparison evidence/native-comparison
```

The export verifier opens every tile with the independent Python Zarr implementation, packs the two or three categorical mask bits, and compares both counts and the exhaustive native dense SHA-256 receipts. For 0139_2 it also compares a different, full, row-major SHA-256 produced by the unchanged top-level official `transfer_array`. The CT command re-decodes the original authenticated CT evidence and recomputes the paired scores; it does not rebuild the saved coordinate maps. These are offline evidence checks, not new claims of running the native library.

## 2. Prepare exact Python and native dependencies

Assumes Linux x86-64 Debian 13 with `git`, `g++`, `pkg-config`, `dpkg-deb`, compatible CPython 3.12 development headers, `uv`, and system libcurl development headers at the Debian locations. No package-management privilege is needed to follow the tested recipe; pre-installed system toolchain and the libcurl headers are prerequisites.

```bash
uv venv --python 3.12 .venv
. .venv/bin/activate
uv --no-cache pip install --no-deps -r requirements-cpu-linux.txt -r torch-cpu-linux.txt
uv pip check
# Explicit opt-in to bounded public downloads for pinned source and build prerequisites:
bash prepare_native.sh --fetch-sources
bash build_native.sh
```

The source is the [unchanged organizer revision](https://github.com/ScrollPrize/villa/tree/3f7e0de539003b2391d99851cb9a84391cb2dbb9) with its source-defined [vc-delta3d (v0.3.2)](https://github.com/ScrollPrize/vc-delta3d/tree/427248122a088bad7d5b1209ea55c311de3378bb). Prepare fetches only the selected official Villa source paths plus the codec, and extracts a private local set of Debian binary header/runtime files; it installs no system-level packages. At measurement time the Debian archive signature and complete Packages.xz digest were verified, then every downloaded package's SHA-256 was checked; the lock records those exact packages. Future mirror changes can make a pinned package unavailable; do not silently substitute. Build uses local dependency content; it completed without fetching or logging in. Binary hashes in the measurement receipt identify that machine's build and are not claimed byte-for-byte deterministic across installations.

The unconfigured upstream convenience install is not the recipe. It may require newer toolchain or CUDA and install unrelated dependencies. Setting `--no-deps` keeps the CPU wheel from being replaced by a GPU-enabled PyTorch. `LD_LIBRARY_PATH` below is deliberately local to the run.

## 3. CPU end-to-end tests, no full CT download

```bash
# Inspect the count and payload without network:
python fetch_comparison_inputs.py --inkrelay ../InkRelay --cache ../official-inputs
# For the chosen proofs, optionally fetch 92 fixed public objects totalling 81,737,443 bytes:
python fetch_comparison_inputs.py --inkrelay ../InkRelay --cache ../official-inputs --fetch
# With a pre-existing cache, use --verify instead of --fetch.

export IR_PYTHON="$PWD/.venv/bin/python"
export IR_ORIGINAL="$PWD/../InkRelay"
export IR_CACHE="$PWD/../official-inputs"
export IR_FIELD_PACK="$PWD/../InkRelay-T2-Field-Pack"
export IR_RESULTS="$PWD/reproduced-results"
bash run_native_checks.sh
```

The fetch is anonymous GET of official masks, transfer meshes and metadata only. CT raw excerpts are already in v1.0 and the field pack; it never downloads the full volumes. These checks discover all 39 windows through the real December reader, compare the full official transfer API with its crop path, regenerate geometrical label coordinates and CT scores, and run dense and pruned label migration. Optional `IR_NATIVE_PREFIX` and `IR_PYTHON_EXTRA` point to an existing build or Python-dependency path. A new result directory is required to avoid overwriting previous proof files.

Run the third prespecified (smallest unflagged T2 canvas with an inherited validation plane) from the same inputs. Naturally, native wall times vary.

```bash
export LD_LIBRARY_PATH="$PWD/native-prereq/debian/root/usr/lib/x86_64-linux-gnu"
export PYTHONPATH="$PWD/native-prereq/native-install"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python sparse_official.py --inkrelay "$IR_ORIGINAL" --cache "$IR_CACHE" \
  --upstream native-prereq/villa-subset --keys 0841_0 \
  --export-dir "$IR_RESULTS/zarr" --out "$IR_RESULTS/sparse-three-plane.json"
python - "$IR_RESULTS" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
a=json.loads((p/"sparse-report.json").read_bytes())
b=json.loads((p/"sparse-three-plane.json").read_bytes())
assert a["upstream_pin"]==b["upstream_pin"]
p.joinpath("sparse-all.json").write_text(json.dumps(a|{"records":a["records"]+b["records"]},indent=2)+"\n")
PY
python verify_export_digest.py --exports "$IR_RESULTS/zarr" \
  --sparse-report "$IR_RESULTS/sparse-all.json" --direct-official "$IR_RESULTS/crop-equivalence.json"
```

Optional arithmetic stress. Compare counts in `evidence/arith-results.json`; no papyrus data are needed.

```bash
vc=./native-prereq/villa-subset/vc_reader
g++ -std=c++20 -O2 -fPIC -shared \
  -I"$vc/src/cpp" -I"$vc/include" test_sparse_arithmetic.cpp -o my-arith-probe.so
python test_sparse_arithmetic.py --probe-library ./my-arith-probe.so --out my-arith-results.json
```

If you modify a code path, source object, supported shape, offset, seam policy, or annotation format, the exactness results do not extrapolate automatically. Prefer the exhaustive mode as a regression check. Always keep whole specimens out of supervised training if using them as a validation reference.
