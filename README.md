# InkRelay

**Lossless sparse label migration (6.08× faster) and full-coordinate 65-layer Zarr export for the Vesuvius Challenge's official C++ ink reader.**

InkRelay transfers reviewed Herculaneum papyrus ink masks from superseded surface renders onto replacement T2 grids—without modifying the pinned official C++ rasterizer (`ScrollPrize/villa` [`3f7e0de`](https://github.com/ScrollPrize/villa/tree/3f7e0de539003b2391d99851cb9a84391cb2dbb9)), without training a model, and without turning unknown pixels into false negative supervision.

[Three-page report (PDF)](docs/InkRelay.pdf) · [Measured results & caveats](docs/RESULTS.md) · [Soundness proof of zero-tile gate](docs/SPARSE-PROOF.md) · [Data card & provenance](DATA.md) · [Linux native reproduction](docs/REPRODUCE.md) · [Release checksums](RELEASE-SHA256SUMS.txt)

---

## Highlights & Measured Evidence

| Component | Scope & Real Scroll Data | Key Measured Result | Exactness / Guarantee |
|---|---|---|---|
| **Zero-Label Tile Gate** (`native-fast-path`, `native-transfer-addendum`) | `PHerc. 1667` (`1667_0`, **1,206,054,834** T2 canvas positions) | **86.91 s → 14.29 s** (**6.08×** faster matched CPU raster+lookup step; **4,281 / 4,650** empty tiles skipped = 92.1%) | **Bit-exact** vs dense official C++ rasterizer across all packed ink, supervision, and validation planes (`0` changed bytes) |
| **Multi-Scroll Sparse Gate** (`native-transfer-addendum`) | `0139_2` (30.3M px), `0139_29` (49.0M px), `0841_0` (279.9M px) | **2.11×** (`0139_2`), **3.36×** (`0139_29`), auto dense fallback **1.00×** (`0841_0`, >60% coverage) | **Bit-exact** vs dense official C++ path & direct `transfer_array` on `0139_2` |
| **Bounded Chunk Atlas** (`native-fast-path`) | 4 real cases across 3 specimens (358.2M candidate positions, `--atlas-cap-mib 256`) | **1.19–1.39×** faster raster+lookup (**1.63–2.53×** lookup alone); automatic cache fallback when cap exceeded | **Byte-exact** match on all 358,247,936 candidate positions |
| **Full-Coordinate 65-Layer Zarr Adapter** (`full-coordinate-adapter`) | `PHerc. 1667` train (`65 × 38,182 × 31,587`) & `PHerc. 0841` held-out validation (`65 × 14,655 × 19,098`) | **2.05 MB** actual Zarr storage representing 289.8B logical uint8 slots; verified through unmodified C++ `InkDataset` at original T2 coordinates (9 CT windows + 22 depth-window checks) | **Pixel-identical** CT & labels; strict specimen isolation; zero unknown pixels treated as negatives |
| **Base 16-Set Release & Field Pack** (`inkrelay-v1`, `t2-field-pack`) | 3 scrolls (`0139`, `0841`, `1667`) + 2 fragments (`0009B`, `0500P2`); 16 mask sets & 39 specimen-disjoint CT windows | **656,728,328** supervised output pixels (434.8M unflagged candidate pixels); 96 CT windows scored | Offline verifiable; upstream warning on `1667_4` preserved and refused by default |

![Three real full-output tile plans, dense vs sparse](assets/native-tile-evidence.png)
*Dense vs. pruned tile rasterization plans on real T2 canvases (`0139_2`, `0139_29`, `0841_0`). Only tiles whose entire possible source UV support falls on empty label chunks are skipped.*

---

## Honest Scope & Limitations

- **Not new text or a trained ink model.** InkRelay is a data-engineering, label-migration, and reader-compatibility contribution. No model was trained, no recognition accuracy gain is claimed, and no previously unread characters were recovered.
- **Geometry comparator.** Against the organizer's December nearest-triangle C++ mapper across 30 prespecified CT windows, the official C++ geometry narrowly leads InkRelay v1.0's standalone local geometry on best-lag high-pass CT NCC (**0.8746** official vs. **0.8731** v1.0; 14 wins vs. 9 wins, 7 ties; see [docs/RESULTS.md](docs/RESULTS.md)). Accordingly, the native fast path builds directly on top of the **unchanged official C++ mapper and rasterizer**, accelerating sparse label migration without altering its output.
- **Explicit preconditions for sparse pruning.** The zero-label tile gate is proved sound ([docs/SPARSE-PROOF.md](docs/SPARSE-PROOF.md)) for pinned revision `3f7e0de`, zero label offset, seam fill disabled, and full-resolution axes ≤ 200,000. It applies to **label planes only** (not geometric validity or distance outputs); when coverage exceeds 60%, `migrate_native.py` automatically falls back to dense CPU rasterization.
- **Timing scope.** The `86.91 s → 14.29 s` (`6.08×`) measurement on `1667_0` is a single-pair matched CPU rasterization+lookup measurement (including gate planning and mask reads, excluding shared mesh/UV setup and Zarr writes), not an end-to-end training benchmark.
- **Upstream flagged source preserved.** Source `1667_4` carries an upstream `suspected_mesh_disagreement` warning. It is included in the v1.0 archive for inspection only and rejected by default in `read_patch` and `migrate_native.py`.

---

## Visual Verification

![Comparison of the same raw CT regions under three maps and the target T2 reference](assets/ct-gallery.png)
*CT texture alignment across 5 specimens (first 5 rows: window nearest each sample's median score; final row: largest loss to global affine).*

![CT, supervision, and label differences on selected real crops](assets/field-evidence.png)
*39-window specimen-disjoint Field Pack (`PHerc. 0841` completely held out): active ink (green), supervised background (blue), inherited validation outside source supervision (amber — never converted into negative labels), and label differences vs. affine/resize on common support (pink).*

---

## Repository Layout & Release Archives

To keep the Git repository lightweight and readable, **all source code, documentation, proof notes, figures, and JSON audit receipts** live directly in this repository, while the **five untouched, SHA-256-verified data & evidence archives** (~73 MB total) are attached to the **GitHub Release (`v1.1.0`)**:

| Directory in Repo | Matching GitHub Release Archive | Contents |
|---|---|---|
| `inkrelay-v1/` | `InkRelay-v1.0.zip` (62.3 MB) | Base 3D surface transfer code, 16 migrated sparse Zarr mask sets, 96 CT verification windows, offline `0139_2` rebuild fixture |
| `t2-field-pack/` | `InkRelay-T2-Field-Pack.zip` (8.4 MB) | 39 real T2 CT crops (24 train / 15 held-out `PHerc. 0841`), pinned official flat loader verification harness |
| `native-transfer-addendum/` | `InkRelay-Native-Transfer-Addendum.zip` (966 KB) | Zero-label tile gate, soundness proof, float32 C++/Python arithmetic stress tests, `0139_2` / `0139_29` / `0841_0` verified native exports |
| `native-fast-path/` | `InkRelay-Native-Fast-Path.zip` (498 KB) | `1667_0` full 1.2B-pixel sparse export, bounded pre-decoded chunk atlas (`--atlas-cap-mib`), native bridge replay |
| `full-coordinate-adapter/` | `InkRelay-Full-Coordinate-Adapter.zip` (1.1 MB) | `lift()` 65-layer ZYX Zarr full-coordinate adapter, 9 original-coordinate CT/label checks + 22 depth-window checks |

---

## Quick Offline Verification (No GPU, No Network, No Paid API)

Download the five release ZIPs from the GitHub Release page, verify their SHA-256 hashes against [RELEASE-SHA256SUMS.txt](RELEASE-SHA256SUMS.txt), and extract them side-by-side into one working directory:

```bash
sha256sum -c RELEASE-SHA256SUMS.txt
for z in InkRelay-*.zip; do unzip -q "$z"; done
```

Install Python dependencies (tested on Python 3.12 with `zarr==3.4.2`, also verified offline on Python 3.10 with `zarr==2.18.3`):

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install numpy scipy tifffile imagecodecs numcodecs google-crc32c Pillow zarr
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

Run the full offline verification suite across all five packages:

```bash
# 1. Base v1.0: 12 unit tests, 96 CT windows, 16 Zarr sets (9,981 chunks), offline 0139_2 rebuild
(cd InkRelay && python patches.py && python -m unittest -v && python replay.py --check && python verify.py --with-zarr && python split_audit.py && python pipeline.py --example --out rebuilt)

# 2. Field Pack: specimen-disjoint label disagreement check (39 real CT windows)
(cd InkRelay-T2-Field-Pack && python score_label_disagreement.py)

# 3. Native Transfer Addendum: bit-exact dense digest & 30-window official C++ comparator replay
(cd InkRelay-Native-Transfer-Addendum && python verify_export_digest.py --exports evidence/zarr --sparse-report evidence/sparse-report.json --direct-official evidence/crop-equivalence.json && python replay_native_compare.py --inkrelay ../InkRelay --comparison evidence/native-comparison)

# 4. Native Fast Path: 1667_0 1.2B-pixel bit-exact digest & native bridge replay
(cd InkRelay-Native-Fast-Path && python verify_export_digest.py --exports evidence/zarr --sparse-report evidence/sparse-1667-complete.json && python replay_native_bridge.py --field-pack ../InkRelay-T2-Field-Pack --bridge evidence/native-mask-bridge)

# 5. Full-Coordinate 65-Layer Zarr Adapter: verify all 1,045 compressed chunks & zero depth fills
(cd InkRelay-Full-Coordinate-Adapter && mkdir -p source-labels && cp -r ../InkRelay-Native-Transfer-Addendum/evidence/zarr/0841_0 source-labels/ && cp -r ../InkRelay-Native-Fast-Path/evidence/zarr/1667_0 source-labels/ && python verify_full_native_layout.py --origin source-labels --converted labels)
```

For full Linux x86-64 C++ native compilation and live-data benchmark reruns against pinned `ScrollPrize/villa` (`3f7e0de`) and `vc-delta3d` (`v0.3.2`), follow [docs/REPRODUCE.md](docs/REPRODUCE.md).

---

## Licensing, Attribution & AI Disclosure

- **Original code**: Licensed under the **MIT License** ([LICENSE](LICENSE)). This grant covers original software only.
- **Data, derived masks, figures, and PDF report**: Derived from [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://scrollprize.org/data) (Angelotti, G. et al., accessed 16 December 2026) and distributed under **[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)** subject to the original source terms. See [DATA.md](DATA.md) for full bibliographic citation and provenance.
- **Upstream software notices**: Preserved in [`upstream-notices/`](upstream-notices/) for `ScrollPrize/villa` (`3f7e0de`, MIT) and `ScrollPrize/vc-delta3d` (`v0.3.2`, MIT).
- **AI assistance disclosure**: AI assistants were used extensively for research, algorithm design, implementation, testing, verification, and documentation. All reported numbers, hashes, and visual figures come from executed code on real public Vesuvius Challenge data—no synthetic or generative letterforms were created.
