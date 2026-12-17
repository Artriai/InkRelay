# InkRelay Field Pack
## Thirty-nine real T2 CT patches, separated by physical specimen

A private, compact integration artifact for Vesuvius Challenge Progress Prizes. It pairs **39 untouched CT ranges** with the InkRelay release's migrated masks and two simple comparisons, then verifies them through the real official flat loader on CPU. It is a reproducible *dataset*, not a result from training an ink detector.

![CT, supervision, and label differences on selected real crops](field-evidence.png)

Green is active ink; blue is supervised background. Amber is inherited validation outside the source supervision mask; this pack does not treat it as ground truth. Pink is a *label difference on common support*, not an error map. Examples are two training patches and two held-out patches, including the largest amber count.

## Withhold the whole specimen

| Loader split | Physical specimens | Crops | Active ink | Supervised background | Ignored |
|---|---|---:|---:|---:|---:|
| Train | PHerc. 0009B (fragment), PHerc. 1667 (scroll) | 24 | 113,754 | 249,032 | 30,430 |
| Validation | PHerc. 0841 (scroll); no representation of this scroll in train | 15 | 59,740 | 176,784 | 9,236 |

**Native resolution, level 0**, 2.399–2.403 µm/px, 17 × 128 × 128 CT voxels per crop. Training covers six segment representations, four crops apiece. The validation specimen has three segment representations, five crops apiece. These are **patch counts, not independent samples of the ancient texts**. None of the previous three smoke-test patches or the source warning set `1667_4` is used.

`audit_holdout.py` verified every CT byte after loader conversion to float, every center-plane label and mask, and the actual train and validation outputs. The organizer's own held-out isolation guard reported **zero shared assets** and refused a deliberately conflicting specimen assignment without reading or training on it. The loader ran on PyTorch CPU with no augmentation, no image normalization and no model steps. This tests one frozen version, not the later C++ I/O path.

A selected training footprint may not touch **any** pixel in the inherited validation mask. On the held-out scroll, evaluate only pixels marked in **both** the inherited validation mask and source supervision mask. In the 15 validation crops, this excluded **7,188 pixels** which were marked in validation but outside source supervision; they remain in the raw evidence, never turned into negative labels. This is a conservative gating choice, not a claim of an error in the organizer's broader labeling process. Always keep the entire PHerc. 0841 specimen held out from training if treating this pack as a split.

## Compare the labels on identical CT

`alternatives.npz` holds nearest-neighbor width/height resize and robust global affine alternatives for each crop, both starting from the same archived old masks. `score_label_disagreement.py` counts class flips on **the intersection of all three usable masks**, using the same CT coordinates for every method. Pairwise support and overlap are also in `label-disagreement.json`.

| Split | Pixels supervised by all three on that side | InkRelay vs affine | InkRelay vs resize |
|---|---:|---:|---:|
| Train | 352,365 | 6,238 (1.77%) | 47,898 (13.59%) |
| Validation | 235,477 | 1,903 (0.81%) | 40,512 (17.20%) |

This is a concrete difference in target supervision, **not an accuracy or generalization measurement**. One cannot choose the correct label by these counts alone. The two alternatives are diagnostics; the official-layout export contains only InkRelay labels. An accuracy experiment would freeze the same physical holdout and compare trained models against an independent label source.

## Reproduce offline

Tested with Linux x86-64, Python 3.12.16, PyTorch 2.12.1+cpu and Zarr 3.4.2. Use the CPU wheel and exact dependency lists. The `--no-deps` flags prevent an FFT helper from requesting a large GPU PyTorch build. Once dependencies are present, the checks use no network and download no data.

```sh
sha256sum --quiet -c SHA256SUMS.txt
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --no-deps -r requirements-cpu-linux.txt
python -m pip install --no-deps -r torch-cpu-linux.txt
python -m pip check
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python audit_holdout.py
python score_label_disagreement.py
```

To keep the real Zarr directory layout and inspect the official loader's data-only config:

```sh
python audit_holdout.py --keep-layout new-local-zarr --out new-result.json
```

It writes a new folder only. Use a fresh path; the config records local paths and is not a turnkey model-training recipe. File names follow [Tutorial 5](https://scrollprize.org/tutorial5#the-dataset), with an explicit `surface_volume_paths` map for the cropped images. CT remains unchanged. Raw ink labels, supervision and inherited validation are stored separately in `data.npz`. The adapter places labels in the middle depth plane only and gates active support as above; no geometry or ink is interpolated in the crop step.

The [pinned official loader](https://github.com/ScrollPrize/villa/tree/1bb4619d1ddb07a5a494f093882b297ccee92a65) is bundled as a verified, unmodified subset under `upstream/`. The harness mounts only the package namespace to avoid unrelated monorepo startup; it **does not mock** patch discovery, isolation, decoding or the official local I/O path.

## Source, selection and bandwidth

Sources are the Vesuvius Challenge [data portal](https://scrollprize.org/data) and [public open-data bucket](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/), plus masks from InkRelay v1.0. `manifest.json` records the exact chart, target scan volume, originally tagged label sources, CT coordinates, asset SHA-256 signatures and old/new mask counts for all 39 crops. A missing sparse source label tile is an all-zero **mask** by layout, but a missing CT object is an error. Source registration warnings are checked against the original package; absence of a warning is not proof of zero error.

Selection code first gates the known masks, excludes warned sets and incomplete tiles, sets minimum counts per patch (256 active ink, 512 active background, 4,096 active pixels), and picks the row-major median then farthest grid tiles. CT values do not select the candidates. The selected CT data are heterogeneous archival samples, not a random sample of the Villa's scrolls.

Each uncompressed official tile is **109 × 128 × 128**, C-contiguous uint8. Fetching exactly its middle 17 layers with HTTP byte ranges instead of all 109 uses 10,862,592 bytes for the 39 crops rather than 69,648,384 bytes. As a control, one full 1,785,856-byte source tile was downloaded; its central range **matched byte for byte**. Total data body fetched, including that control: **12,648,448 bytes**. Range planning checks level-0 array metadata against the original public-input manifest. For reconstructed byte ranges, require status 206, exact Content-Range and exact lengths; no fallback to all source data.

To reproduce from scratch, use the prior InkRelay archive extracted as `ORIGINAL` and the original hash-verified data cache `CACHE`. Most readers should use the already bundled evidence instead:

```sh
python plan_patches.py --inkrelay ORIGINAL --cache CACHE --out new-plan.json
python fetch_ranges.py --plan new-plan.json --out new-ranges --fetch
python assemble_patches.py --inkrelay ORIGINAL --plan new-plan.json --raw-ranges new-ranges --out new-data
python alternate_labels.py --inkrelay ORIGINAL --cache CACHE --manifest new-data/manifest.json --out new-data/alternatives.npz
```

The assembler passes measured source array hashes before pairing. `alternatives.json` also records hashes of the original official mask objects, separately from the transferred mask chunks. Stage paths must be writable local paths, not URLs. The archival source may change; old and new files are not interchangeable.

## Credit and limits

Source data: **Vesuvius Challenge – CT Scans of Herculaneum Papyri**, Angelotti, G.; Parsons, S.; Johnson, S.; Dal Prà, E. R.; Rudolph, J.; Tafforeau, P.; Mirone, A.; Henderson, P.; Schilling, H.; McDonald, F.; Josey, D.; Nader, Y.; Parker, C. S.; Seales, W. B. Source terms and [data documentation](https://scrollprize.org/data). The CT excerpt, labels and figures retain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) and must retain credit. Changes: CT cropping without changing values, geometry-based mask remapping, cautious support filtering, and figures. Our original code is MIT; official source is MIT under its own copyright and license. AI assistance was used. Nothing here discloses or reads new text.

## 中文摘要

这不是上一轮的单块演示。39 块都是额外获取的真实 T2 CT。24 块来自 PHerc. 0009B 残片和 PHerc. 1667；另 15 块来自整卷留出的 PHerc. 0841，训练端没有这卷任何表面或标签。主办方固定版加载器全部实读，验证隔离检查通过。另外有 7,188 个仅有旧验证标记、未进入监督掩膜的位置不按阴性处理。附数据、可导入布局、校验、对照图和仿射/缩放差异；没有训练、不宣称识字率提升。
