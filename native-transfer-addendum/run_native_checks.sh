#!/bin/bash
set -uo pipefail
work="$(realpath "$(dirname "$0")")"
n="${IR_NATIVE_PREFIX:-$work/native-prereq}"
v="${IR_PYTHON:-$work/../integration-audit/repro-venv/bin/python}"
old="${IR_ORIGINAL:-$work/../cleanproof/InkRelay}"
root="${IR_CACHE:-$work/../cache}"
pkg="${IR_FIELD_PACK:-$work/repro/InkRelay-T2-Field-Pack}"
out="${IR_RESULTS:-$work/native-results}"
for file in "$v" "$old/catalog.json" "$pkg/test-results.json" "$root" "$n/native-install/vc_reader"; do
    if [ ! -e "$file" ]; then printf 'Missing required local input: %s\n' "$file" >&2; exit 24; fi
done
mkdir -p "$out"
source="$n/villa-subset"
export LD_LIBRARY_PATH="$n/debian/root/usr/lib/x86_64-linux-gnu"
export PYTHONPATH="$n/native-install${IR_PYTHON_EXTRA:+:$IR_PYTHON_EXTRA}"
if [ -d "$work/../vendor" ] && [ -z "${IR_PYTHON_EXTRA:-}" ]; then
  export PYTHONPATH="$PYTHONPATH:$work/../vendor"
fi
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
tests="$out/run-exit-status.tsv"
test ! -e "$tests" || exit 25
probe() {
    case=$1;shift
    echo "Running: $case"
    "$@" > "$out/$case.log" 2>&1
    status=$?
    printf '%s\t%d\n' "$case" "$status" >> "$tests"
    tail -4 "$out/$case.log"
}
probe field39 "$v" "$work/native_loader_audit.py" --dataset-pack "$pkg" --upstream "$source" --out "$out/native-reader.json"
probe crop-fidelity "$v" "$work/compare_native_api.py" --inkrelay "$old" --cache "$root" --upstream "$source" --out "$out/crop-equivalence.json"
probe native-baseline "$v" "$work/official_transfer_comparison.py" --inkrelay "$old" --cache "$root" --upstream "$source" --out "$out/native-comparison"
probe sparse-native "$v" "$work/sparse_official.py" --inkrelay "$old" --cache "$root" --upstream "$source" --out "$out/sparse-report.json" --export-dir "$out/zarr"
cat "$tests"
awk -F '\t' '$2 != "0" { fail=1 } END { exit (NR != 4 || fail) }' "$tests"
