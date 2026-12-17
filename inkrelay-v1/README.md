# InkRelay

**Reuse reviewed ink masks when a papyrus surface is re-registered.** InkRelay moves annotations to replacement T2 renders by matching the same sheet in 3D, without training a model or looking at CT intensities during the fit. The package contains working code, 16 transferred mask sets, and a paired CT/label example. It is a research contribution, not an official label release or a claim to have recovered text.

[Three-page report](InkRelay.pdf) · [Data, credit and caveats](DATA.md) · [Per-window results](evidence/ct.json) · [Per-set counts and source flags](evidence/split_audit.json)

## Why use it?

In the 16 December 2026 [public catalog](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.json), 16 reviewed ink-label sets refer to surface volumes marked as superseded. The replacement renders cover the same papyrus but **their pixel coordinates have changed**. Copying coordinates can place a stroke on the wrong fiber. A single affine correction can still miss local shifts. This package provides the masks already resampled on the replacement grids, as well as a way to repeat the transfer.

The affected material spans three scrolls (PHerc. 0139, 0841, 1667) and two fragments (PHerc. 0009B and 0500P2). The catalog lists old-render retention dates from 9 February to 2 March 2027. These dates are not confirmed deletion dates.

![Comparison of the same raw CT regions under three maps and the target T2 reference](evidence/ct-gallery.png)

The first five rows show the window nearest each sample's median local score, not its best. The final row shows the largest loss to the affine baseline. The pictures show a central depth band; the scores use the common depth slab.

## Try a real example offline

Tested on Linux x86-64, Python 3.12.16, CPU only. After installing the pinned requirements, the following checks require **no network, account, GPU, paid API or model weights**. Run from this directory in an ordinary Python environment (without `-O`).

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
python patches.py
python -m unittest -v
python replay.py --check
python verify.py --with-zarr
python split_audit.py
python pipeline.py --example --out rebuilt
```

- `patches.py` reads a real **28 × 128 × 128** T2 CT stack, with 16,384 supervised pixels and 12,384 supervised positives. Add `--out pair.npz` to save it locally.
- The 12 tests include synthetic shifts, holes, a layer jump, a reflected chart, missing CT, a source warning, and a complete real rebuild of set `0139_2`. The rebuild compares every decompressed mask tile against the distributed output.
- `replay.py --check` recomputes the CT metrics for all 96 archived windows and checks them against the released scores. Offline replay uses **stored sampling coordinates**. To regenerate the coordinates from meshes, see below.
- `verify.py --with-zarr` independently decompresses all 9,981 stored tiles across 42 arrays, checks the binary values, extents and counts, then checks representative tiles from every array with the Zarr library. `split_audit.py` counts the intersections of the released masks and reproduces the secondary summaries.
- `python figures.py` redraws both PNG comparisons from archived measurements. Font rendering can vary. Use `sha256sum -c SHA256SUMS.txt` **before** redrawing figures to check the distribution.

## Use the data, not just the scores

```python
from patches import read_patch

# Bundled public data, PHerc. 0139, segment 20260317000000, T2 chunk row 7, column 9.
pair = read_patch("0139_2", 7, 9)
ct = pair["ct"]                   # uint8, axes (depth, y, x)
ink = pair["ink"]                 # boolean label plane
eligible = pair["loss_mask"]      # supervision AND NOT inherited validation
print(ct.shape, eligible.sum(), (eligible & ink).sum())
```

For other tiles, supply the local T2 object tree under `cache=...`, matching the exact target path in `catalog.json`. The reader never substitutes zeros for missing CT. The verification cache contains *sampled* CT windows, not the complete renders. Only the bundled/manifested source objects have pinned checksums. For direct Zarr use:

```python
import zarr
base = "data/0139_2/"
s = zarr.open_array(base + "supervision.zarr/0", mode="r")
a = zarr.open_array(base + "inklabels.zarr/0", mode="r")
roi = (slice(896, 1024), slice(1152, 1280))
supervised = s[roi] > 0
positive = (a[roi] > 0) & supervised
print(supervised.sum(), positive.sum())
```

**Do not train on every nonzero ink pixel.** A zero supervision bit means unknown, not negative. Keep `validation` separate wherever present. The optional mask does not define a complete experimental split; explicitly hold out physical areas, including corresponding regions in other renders, before doing any training or testing. A missing validation plane does not mean the set is safe to use on both sides of a split.

- **652,152,256** supervised pixels on the old rasters become **656,728,328** on the new ones. Different canvas shapes, resampling and rejection change the pixel count. These are **not** new annotations or independent observations.
- **156,822,357** of the 159,804,910 positive output pixels lie inside supervision.
- An upstream mesh-disagreement warning applies to `1667_4`. It is distributed for inspection and included in all primary comparisons, but `read_patch` refuses it by default. Excluding that entire set and all inherited validation pixels leaves **434,753,807 candidate pixels** before experiment-specific holdouts. Four sets have no such candidates because their inherited validation covers all supervised positions.

## What improved?

Equal weight per window, six windows per set. The outcome is normalized cross-correlation (NCC) of **CT texture**, not letter accuracy.

| Sample | Windows | Canvas resize | Global affine | InkRelay |
|---|---:|---:|---:|---:|
| PHerc. 0009B | 6 | 0.021 | 0.727 | 0.912 |
| PHerc. 0139 | 30 | 0.549 | 0.706 | 0.900 |
| PHerc. 0500P2 | 6 | 0.012 | 0.904 | 0.941 |
| PHerc. 0841 | 18 | 0.021 | 0.810 | 0.911 |
| PHerc. 1667 | 36 | 0.033 | 0.546 | 0.831 |
| **All** | **96** | **0.190** | **0.679** | **0.880** |

Local transfer beat resizing in 95/96 windows and the affine fit in 93/96. The three losses to affine are all on `0139_2`; the largest is about 0.031 NCC. With no depth shift, means are 0.116, 0.441 and 0.571. Excluding the six windows from the flagged source, the best-lag means are 0.201, 0.691 and 0.885. The 96 windows are clustered by sample and selected near labeled regions. These descriptive results are not independent trials or estimates of whole-surface accuracy.

![T2 model preview and contours from the same PHerc. 1667 region](evidence/overlay.png)

This example was selected for dense labels, not high agreement. The pale areas are a **model prediction**, not observed ink. Orange outlines represent supervised positive labels. Resizing and local transfer look similar here.

**A separate check does not establish an ink-recognition improvement.** Six PHerc. 1667 segments have paired public downsampled model previews. Sample one pixel per 8 × 8 block of the old supervised raster, use reverse geometry to map to T2, and retain the 7,767,621 of 7,793,991 sampled points valid for all methods. Segment-macro ROC AUC against the T2 preview: unchanged addresses 0.7666, resize 0.9078, affine 0.9158, InkRelay 0.9160. The last two are practically tied. A separate check using the delivered masks directly on the target sampling grid gives 0.9158; it is not a paired comparison. These JPEG previews are neither independent labels nor a new reading. No training was run.

## How the transfer works

1. **Nearby charts only.** Both TIFXYZ meshes must use the same physical CT volume, similar chart coordinates and the same orientation. Raster coordinates are (y, x); mesh positions are (X, Y, Z) in voxels. The fit samples a 36 × 36 lattice, projects from an initial canvas resize, then iterates a global least-squares affine fit with trimming at the 85th residual percentile. This is also the affine baseline.
2. **Local correction.** At 16-pixel control nodes, start from the affine seed and take four bounded Gauss–Newton steps on the bilinear source surface. Reject invalid geometry, distances above 25 µm, normal cosine below 0.88, displacement from the seed above 70 µm or a two-step return error above 6 µm. These are engineering thresholds, not guarantees against sheet jumps.
3. **Transfer only where supported.** Require all four cell corners and bound the local Jacobian at each corner (determinant strictly between 0.55 and 1.70, edge stretch under 1.5). Interpolate coordinates, then sample the binary masks jointly by nearest neighbor. Rejected cells have no supervision. This does not repair errors already present in the original annotation.
4. **Check geometry with intensity, not vice versa.** In each source ink plane, inspect every fourth pixel in each stored 512 × 512 tile. Keep tiles with at least 16 sampled positives; choose a positive nearest the sampled centroid. Select six evenly spaced tile indices in row-major order, then center the evaluation in the T2 grid using canvas scaling. `audit_source.py` regenerates these positions. No score is used to pick centers. All 96 planned windows were scorable.
5. **Use matched support.** Compare 28 × 28 positions on level 0 for 9.362 µm sources and level 2 for finer sources. Subtract a lateral Gaussian blur, smooth along depth and compute Pearson correlation over the common accepted spatial locations and central depth slab. Each map may choose one integer lag per window (±4 or ±16 depth planes, respectively), never a separate lag per pixel. Zero-lag scores are also retained. Both renders derive from the same physical scan; this tests geometric consistency, not cross-scan generalization.

## Full rebuild from original public inputs

```sh
# No network: list the number of pinned objects and total bytes.
python pipeline.py --sets all --checks --inspect

# Explicitly opt into anonymous public S3 reads. Use a fresh output directory.
python pipeline.py --sets all --fetch --checks --cache cache --out reproduced
python verify.py reproduced --with-zarr
python audit_source.py --cache cache
python replay.py --cache cache --check
```

Omit `--checks` to regenerate only the masks (~579 MB of original inputs instead of ~1.18 GB). Without `--fetch`, the pipeline reads and verifies the local cache only. A stale object or SHA-256 mismatch stops the run. Use a new output path for each rebuild. Temporary files and dependencies require additional disk space. Pixel-rounding ties and compressed bytes may vary across platforms.

With a separately downloaded public `metadata.json`, run `python audit_source.py --metadata metadata.json` to compare today's supersession links with this frozen set. Changes in the live catalog are expected over time. This release is for the specific archived layouts described in [DATA.md](DATA.md), not a universal Zarr conversion library.

**Provenance and disclosure.** Data and derived illustrations: Vesuvius Challenge, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) as described in [DATA.md](DATA.md). Code: [MIT](LICENSE). AI assistance was used extensively for research, design, implementation, testing and documentation. The images come from the cited CT data, model outputs and masks, not generated letterforms.

