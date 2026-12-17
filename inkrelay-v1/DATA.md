# Data card · InkRelay 1.0

## Source and license

All papyrus CT samples, surface meshes, reviewed labels and model previews in this package come from the [Vesuvius Challenge data portal](https://scrollprize.org/data). The [public snapshot](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.json) was read on **2026-12-16 UTC**. The selected physical volumes are 2025 scans from ESRF Grenoble, not scans of the four legacy scrolls acquired at Diamond Light Source before 2025. Sample identifiers and dates refer to the **actual target volumes**; a segment's name or date can be older.

Suggested dataset citation, with the author names in bibliographic order:

Angelotti, G.; Parsons, S.; Johnson, S.; Dal Prà, E. R.; Rudolph, J.; Tafforeau, P.; Mirone, A.; Henderson, P.; Schilling, H.; McDonald, F.; Josey, D.; Nader, Y.; Parker, C. S.; Seales, W. B. [*Vesuvius Challenge – CT Scans of Herculaneum Papyri*](https://scrollprize.org/data). Vesuvius Challenge. Data accessed 16 December 2026.

The data portal specifies [Creative Commons Attribution–NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/) unless otherwise noted for an asset. Preserve the source attribution and license, indicate changes, and check the source terms before reuse. No commercial rights or endorsement are implied. The code license in `LICENSE` applies **only to original software**, not the data, images, or their underlying rights. The package's data and derived illustrations, including the report, are offered under CC BY-NC 4.0 subject to the underlying terms.

**Changes from source.** This release resamples the three published annotation-plane types onto replacement surfaces, converts storage layouts, extracts CT and prediction crops, and produces comparisons, summary statistics and annotations over images. It does not alter the source objects in place. The files under `example/` are source excerpts in their original storage layouts. The images contain source-derived measurements; no synthetic letterforms were drawn.

## Selection and identifiers

In the snapshot, join each `ink-labels` entry's target render with its segment's `layers-zarr` entry. Retain only those with an explicit `superseded_by` path. Pair the old mesh and its replacement in that same target volume. The resulting 16 links agree with the frozen catalog; the script `audit_source.py` checks the render join and the six centers per set. The metadata snapshot itself is not bundled; its transport SHA-256 and the exact source keys, lengths and hashes of **682** inputs are in `inputs.json`.

| Sample | Type | Actual scan ID | Target volume ID | Pitch (µm) | Sets |
|---|---|---|---|---:|---:|
| PHerc0009B | fragment | 20250718080859 | 20250820154339 | 2.401 | 1 |
| PHerc0139 | scroll | 20250720065842 | 20250728140407 | 9.362 | 5 |
| PHerc0500P2 | fragment | 20250508033249 | 20250526151718 | 2.215 | 1 |
| PHerc0841 | scroll | 20250721195912 | 20260319124803 | 2.403 | 3 |
| PHerc1667 | scroll | 20251204164204 | 20251217075048 | 2.399 | 6 |

Use the key in the table below to find `data/<key>/relay.json`, then the exact segment, old and new render, label path, TIFXYZ paths and shapes. Keys are short names used only in this package. All object keys are relative to [the open data bucket](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/). `catalog.json` also records the original registration type and the retention dates associated with superseded renders. The dates do not guarantee that objects remain accessible.

| Key | Segment | Source registration | Supervised: original | Supervised: T2 | Candidate mask* |
|---|---|---|---:|---:|---:|
| 0009B_3 | 20250919125754 | transferred | 44,309,156 | 44,163,369 | 31,616,632 |
| 0139_2 | 20260317000000 | native | 1,071,121 | 1,064,050 | 1,064,050 |
| 0139_4 | 20250831000000 | native | 1,629,734 | 1,613,095 | 1,613,095 |
| 0139_6 | 20260302000000 | native | 576,220 | 568,962 | 568,962 |
| 0139_14 | 20260108000000 | native | 555,629 | 547,062 | 547,062 |
| 0139_29 | 20260115000000 | native | 1,190,307 | 1,167,728 | 1,167,728 |
| 0500P2_26 | 20250825181859 | transferred | 45,291,573 | 45,424,763 | 0 |
| 0841_0 | 20260221022814 | transferred | 19,440,069 | 19,401,997 | 0 |
| 0841_1 | 20260220213127 | transferred | 24,334,267 | 24,248,037 | 0 |
| 0841_2 | 20260220214732 | transferred | 14,940,957 | 14,938,775 | 0 |
| 1667_0 | 20251212185248 | transferred | 25,442,627 | 25,718,494 | 19,565,046 |
| 1667_3 | 20251208130119 | transferred | 19,895,207 | 20,145,182 | 13,658,585 |
| 1667_4 | 20251223230000 | transferred | 51,502,655 | 51,984,106 | 0 |
| 1667_7 | 20240304144031 | transferred | 252,744,550 | 255,098,039 | 223,843,732 |
| 1667_15 | 20240304141531 | transferred | 53,581,425 | 54,145,818 | 54,145,818 |
| 1667_19 | 20240304161941 | transferred | 95,646,759 | 96,498,851 | 86,963,097 |

\* Candidate mask = supervision minus inherited validation, removing the whole source flagged for suspected mesh disagreement (`1667_4`). This is an exclusion rule **before**, not a substitute for, a train/test split. Zero candidates do not mean empty data; some sets are entirely reserved by the inherited mask. The source flag was not determined from our scores.

## Files, semantics and failure modes

- `data/<key>/{inklabels,supervision,validation}.zarr/0`: one level of uint8 binary data (0, 255); validation is present only where provided. Array axes are `(y, x)` at the replacement render's level 0. Each Zarr v2 group includes OME-NGFF 0.4 multiscale metadata with pitch in µm. The 512 × 512 zlib-compressed chunks use slash-separated indices and zero fill. No multilevel pyramid is generated. These masks are separate from the `(depth, y, x)` surface-volume arrays.
- `inklabels` marks positive labels. Only use it with `supervision > 0`. An absent tile means an all-zero mask, not necessarily a negative example. Rejected pixels are unsupervised. The three masks do **not** separately encode rejected geometry and pre-existing unlabeled regions. Never fill absent raw CT chunks with artificial zeros.
- Five input sets are marked native, eleven already transferred. Source metadata describe seam filling and previous mapping quality for these latter sets; `evidence/source_flags.json` retains that information. The indexed label-plane lists used here do not include a per-pixel `mapping_validity` plane. This package cannot distinguish previously seam-filled from measured pixels. It does not certify that all upstream labels hit the intended sheet. In particular, the original transfer for PHerc. 1667 segment 20251223230000 (`1667_4`) reports possible mesh disagreement. Treat it as inspection-only unless separately validated.
- `evidence/windows/` contains all 96 CT comparisons (uint8 source/target crops, mapping coordinates, scale and acceptance). `evidence/overlay.npz` is a label-dense crop of PHerc. 1667 segment 20240304144031 with its public prediction preview. `evidence/prediction.json` gives all six segment-wise proxy comparisons. The CT and model diagnostics are not new ground truth.
- `example/` supplies the 14 source objects required for one mask regeneration plus one public T2 chunk used by `patches.py`. The full public source cache is not included. If original objects are retired, the masks, test case, figures, CT replay and split audit remain usable offline with dependencies installed.
- `relay.py` deliberately accepts the archived single-shard, Blosc-compressed, uint8 Zarr v3 source label arrays with a CRC32C-protected index, rather than arbitrary Zarr variants. `geometry.py` expects same-frame TIFXYZ charts. This implementation does not align unrelated scans, large folds, different chart conventions or reversed orientations.
- `SHA256SUMS.txt` covers every distributed file other than the manifest itself. The public inputs are pinned separately in `inputs.json`. No hosted service, accounts, API keys or training checkpoints are required to use the delivered results.

## Responsible interpretation

This is an independent, AI-assisted research contribution. It is not a Vesuvius Challenge release, a transcription or an endorsement by its organizers. Metrics refer to sampled windows, not every pixel. A stronger demonstration for practical ink detection would hold out independent physical regions and compare downstream models trained with the alternative masks; that experiment is not part of this package.

