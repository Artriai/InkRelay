# InkRelay native fast path · Tier II

This private supplement builds on **InkRelay Native Transfer Addendum**. It adds an optional bounded packed-label reader, its exact proof on a large real label set, and the connection from the **newly migrated** masks back to the official December InkDataset. It contains no trained model, training output, recovered text, or submission receipt.

## 1. New measured evidence

### A full 1,206,054,834-position T2 label canvas

On PHerc1667’s unflagged `1667_0` replacement, the sparse gate rasterized **369 of 4,650 tiles** and the independent dense CPU run checked that the **4,281 omitted tiles (92.1%) contain no nonzero labels**. Every packed ink, supervision, and validation value is identical across the whole frame. An independent Zarr 3.4.2 decoder checked the actual production files against the dense hash. The original unpruned CPU label-renderer traversal took 86.91 s; the pruned traversal and gate plan took 14.29 s on one paired run, **6.08× faster** within that step. These times include result hashing and mask reads but exclude shared geometry preparation and Zarr writing. They are single-pair, case-specific measurements, not an end-to-end benchmark.

The larger case adds one distinct physical specimen to the earlier three full-image proof cases. No geometry validity or distance image is exported. The labeled masks are remappings of existing annotations, not discoveries of new ink.

### Optional bounded pre-decoded chunks

The new atlas stores only existing 512×512 compressed-mask chunks in one packed-byte array, with one all-zero chunk and a calculated integer lookup per source tile. No source CT is dumped into memory. The CLI starts with ordinary cached reads; `--atlas-cap-mib 256` enables the atlas if it fits. The cap bounds the atlas buffer and index table, not the whole process RSS. When the chosen cap is exceeded, the original chunk-cache lookup is used.

In four real cases (three specimens, 358,247,936 candidate positions) each new byte from the atlas exactly matched the earlier lookup. Raster+lookup time with atlas preparation included was **1.19–1.39× faster** on these per-tile paired measurements; label-lookup alone was **1.63–2.53× faster**. The largest atlas was 225,714,800 bytes (about 215 MiB). We also ran the user CLI end-to-end on real lower- and higher-density targets, re-decoded both outputs against the dense baseline, and confirmed that a 1 MiB cap triggers the fallback. These tests do not change the geometry or the earlier administrative recommendation.

### End-to-end handoff, labels actually read from new files

Four retained CT windows from PHerc1667 use the **new official-native migrated** supervision; five windows from all-held-out PHerc0841 use their native migrated validation-intersection labels. These are all nine eligible prespecified records in the two catalog rows, not a hand-selected subset by outcome. The untouched December CPU reader actually opened the new 2D Zarr masks, and independently checked the exact same 2D pixels against Python Zarr before center-plane packaging for official InkDataset. The official loader read all nine final CT+label patches and its duplicate-specimen negative control correctly rejected overlap.

| Physical specimen and split | Patches | Positive | Trusted negative | Ignored |
|---|---:|---:|---:|---:|
| PHerc1667 training | 4 | 16,852 | 40,140 | 8,544 |
| PHerc0841 validation only | 5 | 24,679 | 56,246 | 995 |

No inherited validation footprint enters the training patches. Validation uses source validation intersected with trusted supervision. The new labels can differ from earlier InkRelay geometry, but this is not evidence of better detection: no model steps were run.

## 2. Run against the existing packages

From this extracted directory, with the previous addendum's compiled native environment, dependencies and official input cache:

```bash
A=../InkRelay-Native-Transfer-Addendum
export LD_LIBRARY_PATH="$A/native-prereq/debian/root/usr/lib/x86_64-linux-gnu"
export PYTHONPATH="$A/native-prereq/native-install"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python migrate_native.py --inkrelay ../InkRelay --cache ../official-inputs \
  --upstream "$A/native-prereq/villa-subset" --key 1667_0 \
  --output new-labels --atlas-cap-mib 256

# Requires 0841_0 produced into new-labels/ by the same process.
python native_mask_bridge.py --field-pack ../InkRelay-T2-Field-Pack \
  --exports new-labels --upstream "$A/native-prereq/villa-subset" --out bridge-run

# No native build required for this supplied-data receipt replay:
python replay_native_bridge.py --field-pack ../InkRelay-T2-Field-Pack \
  --bridge evidence/native-mask-bridge

# Single-pass Python Zarr verification of the included full PHerc1667 output:
python verify_export_digest.py --exports evidence/zarr \
  --sparse-report evidence/sparse-1667-complete.json
sha256sum -c SHA256SUMS.txt
```

The preceding addendum's six-catalog-row input cache already includes all mesh and label data required by this supplement. No further CT object downloads are needed; the field pack contains the fixed CT crops and official source coordinates. To reproduce native C++ output, see the previous addendum's `REPRODUCE.md`. To confirm the atlas's exact byte comparison on its four rows, run `atlas_gather.py` the same way as `benchmark_native.py` there.

Attribution: [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://scrollprize.org/data) and the licensed data cited by the original package. Images, labels and other derivatives: CC BY-NC 4.0. Original code only: MIT. The exact unmodified native library is from [ScrollPrize Villa revision 3f7e0de](https://github.com/ScrollPrize/villa/tree/3f7e0de539003b2391d99851cb9a84391cb2dbb9). AI assisted development, analysis and drafting; all measured claims were executed and verified. No external action has been taken.
