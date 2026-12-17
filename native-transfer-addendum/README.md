# InkRelay Native Transfer Addendum

Private December 2026 candidate for the Vesuvius Challenge [Progress Prize](https://scrollprize.org/prizes#progress-prizes). This addendum **runs with the organizer's unchanged C++ code**, and contains a usable optional mask migration fast path. It does not claim previously unread ink, better recognition accuracy, a win, or committee endorsement. No submission was made.

- Original package: **InkRelay-v1.0.zip**, for source catalog, hashes, geometry scripts, and 30 CT window inputs.
- Companion field pack: **InkRelay-T2-Field-Pack.zip**, for 39 already packaged real CT+label windows and November reader reference.
- These addendum examples are small standard sparse Zarr label arrays. The December smoke test actually replayed the companion field pack with the official native reader; it did not train a model.
- See `RESULTS.md` for measured scope and caveats, `REPRODUCE.md` for offline and native modes, `SPARSE-PROOF.md` for the skip condition, and `evidence/` for original score JSON and independently validated exports.

![Three real full-output tile plans, dense vs sparse](native-tile-evidence.png)

## What the optimization changes

First prepare the exact same nearest-triangle UV map as the pinned official code. Find target tiles whose whole possible source UV support is confined to empty label chunks. These tiles cannot contain **any** of the applicable ink, trusted-background/ink supervision, or held-out validation bits. Skip native rasterization of those tiles and store standard implicit zero fills; use the pinned official rasterizer unchanged on all other tiles.

This is not equivalent to dropping unmapped parts of a scan. A skipped tile may still have valid 3D correspondence. It is guaranteed zero **for the label planes only**. Zero offset and seam fill disabled are explicit preconditions. If you need geometric validity/distances, use the existing dense path.

## Use the fast path

The one-pass CLI verifies the exact input hashes, chooses sparse or dense CPU rasterization by coverage, and writes a report and a standards-compatible Zarr layout. By default it uses the proven zero-tile gate when at most 60% of pixels are in candidate tiles; otherwise it falls back to the same dense CPU renderer. This threshold is deliberately conservative, not a calibrated cost model. It does not need the CT volume data itself; it needs source annotation shards, old/T2 meshes and surface array metadata. The example below refuses any source with the catalog's `suspected_mesh_disagreement=true` flag, and leaves the original data unchanged.

```bash
export LD_LIBRARY_PATH="$PWD/native-prereq/debian/root/usr/lib/x86_64-linux-gnu"
export PYTHONPATH="$PWD/native-prereq/native-install"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python migrate_native.py --upstream native-prereq/villa-subset \
  --inkrelay ../InkRelay --cache ../official-inputs --key 0139_2 \
  --output my-output
```

Use `--strategy dense` or `--strategy sparse` for an explicit production override, or run `sparse_official.py` as shown in the reproducibility guide to compare exhaustive and pruned migration. The automatic selection does not promise a fixed speedup. Exported arrays are `my-output/<key>/<key>/{inklabels,supervision,validation}.zarr/0` (validation only where inherited). The shape/pitch and source render identifiers in `relay.json` must match the intended CT target. This package does not include the full target CT volume or convert the exported full masks to the loader's segment packaging convention automatically; see the companion field pack for that bridge.

## Attribution and AI

Dataset: [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://scrollprize.org/data), cited in the original package's `DATA.md`. Source object keys and exact measurements are interlinked through that package's `inputs.json` and the receipt files here. Label data and their derivatives are CC BY-NC 4.0 unless the original asset specifies otherwise; attribution is required. Changes: surface remapping, Zarr storage, cropped excerpts and aggregate comparisons. See [license](https://creativecommons.org/licenses/by-nc/4.0/). Code only is MIT. Separate notices accompany pinned ScrollPrize/villa and vc-delta3d. AI assisted the design, coding and drafting; the included results were executed and measured on the cited data. No synthetic ink or favorable test windows were introduced.
