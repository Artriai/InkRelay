# Measured results

## Exact full-canvas label migration

Three complete, unflagged live-data T2 label canvases from PHerc0139 and PHerc0841: **359,250,743 output positions** checked against unpruned CPU label migration, zero changed label bytes once packed. The planned gate skipped **420/1,426 tiles (29.5%)** and kept 261,757,952 candidate pixels (72.9% of the output areas). An exhaustive second pass confirmed that every omitted tile really was all-zero in all input-applicable mask planes. Separate Zarr re-decoding checked every written or implicit-zero output. For 0139_2, the full row-major result is also byte-for-byte identical to the separate official high-level `transfer_array` call across its entire output.

| T2 target | Output pixels | Zero tiles skipped | Exact preserved planes | CPU matched-step speedup |
|---|---:|---:|---|---:|
| 0139_2 | 30,321,827 | 83/132 | inklabels, supervision | 2.11× |
| 0139_29 | 49,047,726 | 146/192 | inklabels, supervision | 3.36× |
| 0841_0 | 279,881,190 | 191/1,102 | inklabels, supervision, validation | 1.00× |

**Runtime scope.** The speedup is the median matched CPU raster-and-categorical-lookup step, including gate planning in the pruned denominator, excluding shared mesh/UV preparation, archive file writing, model inference, and testing overhead. Each run clears the decoded source chunk cache; dense/sparse order alternates (3 pairs per smaller target, 2 pairs on 0841_0). The same underlying native CPU renderer and mask reader are used in both paths. An earlier cold one-off test on 0841_0 was slower when forced sparse despite skipping tiles. Those dense validation labels occupy much of the output, so the production command defaults to an explicit dense fallback above 60% active area. Both auto branches were executed on actual data: 0139_2 took the sparse path; 0841_0 took the dense path. Both outputs independently matched the exhaustive reference exactly. This is not an end-to-end or universal performance claim.

## December official reader compatibility

Unmodified `InkDataset` on CPU through official `vc_reader.reader.zarr_group` and the compiled C++ extension. It read and matched all **39** real 17×128×128 CT-plus-mask patches in the existing specimen-disjoint fixture. No new training and no changed pixels vs the November reader. The independent check also rejects a deliberate shared-specimen negative control. PHerc0009B and PHerc1667 contain the 24 training examples; the entire PHerc0841 specimen is restricted to the 15 held-out patches. Label categories were 113,754 positive / 249,032 trusted negative / 30,430 ignored in training, and 59,740 / 176,784 / 9,236 in validation. We do not infer validation labels in unlabeled regions.

Historical context: the original smoke was the prior Python reader at a different pin. This executed check addresses the newer, built-from-source C++ backend, not a re-run of that backend. The present geometry tests export label arrays only, not reader training or validation geometry.

## Strong geometry comparator, including the unfavorable result

Compared 30 prespecified original CT windows, six each on five different specimens, using the same common support and actual label lookup addresses, independently replayed. All 30 were scoreable. The reference is the organizer’s December nearest-triangle mapper and C++ renderer, with no seam filling and canonical distance limit for each source’s pitch. In six real 0139_2 crops the native-only crop path also matched the official high-level API label and validity bytes exactly (13,824 each).

| Common-window high-pass CT NCC | Official C++ | Original InkRelay local geometry |
|---|---:|---:|
| Mean with common bounded depth-lag search | 0.8746 | 0.8731 |
| Mean at zero lag | 0.5566 | 0.5589 |

The official method was better in 14 windows, InkRelay was better in 9, and 7 were tied for best-lag NCC. The stronger official baseline narrowly leads on best-lag score. **Do not claim better geometry or improved ink detection.** There is a small difference in the other direction at zero lag, not compelling evidence of model benefit. The real new contribution is exact label migration with fewer raster operations when the annotation is sparse, coupled with verified native ingestion.

## Code and data limits

Tests used two fragments/three scroll specimens only for the 30-window comparison, two scrolls for the full-canvas bit comparisons, and three specimens for the reader pack. The pre-existing flagged 1667_4 source was excluded, and the original catalog's other 13 masks were not exhaustively retested in this addendum. Zero offsets and no seam filling are required for safe sparse mode. The data are official open specimens, not previously unread or newly annotated letters. The many pixels in an inherited full validation mask need not all have trusted ink supervision; consumers should preserve the original independent semantics and intersect them as appropriate, not silently turn unknown pixels into negatives.
