"""Prove the crop-only control agrees with upstream transfer_array on a real canvas."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from official_transfer_comparison import PIN, build, mount, read, surfaces

KEY = "0139_2"


def run(bundle, cache, upstream):
    mount(upstream.resolve())
    sys.path.insert(0, str(bundle.resolve()))
    from relay import Masks
    from vesuvius.tifxyz_label_transfer.core import transfer_array

    d = read(bundle / "catalog.json")[KEY]
    ih = {r["path"]: r["sha256"] for r in read(bundle / "inputs.json")["files"]}
    source_old, target = surfaces(d, cache, ih)
    ras, source_shape, target_shape, distance = build(d, cache, (source_old, target))
    source = Masks(d, cache)
    labels = np.zeros(source_shape, np.uint8)
    for j, i in source.keys:
        y, x = j * 512, i * 512
        h, w = min(512, source_shape[0] - y), min(512, source_shape[1] - x)
        assert h >= 0 and w >= 0
        labels[y : y + h, x : x + w] = source.tile(j, i)[:h, :w]
    full, valid, _, meta = transfer_array(
        source_old,
        target,
        labels,
        output_shape=target_shape,
        tile_size=512,
        workers=2,
        query_batch_size=32768,
        fill_seams=False,
        rasterizer="native",
    )
    assert full.shape == valid.shape == target_shape
    boxes = []
    for i, (y, x) in enumerate(read(bundle / "ctplan.json")[KEY]):
        y0, y1 = y - 24, y + 24
        x0, x1 = x - 24, x + 24
        tile = ras.rasterize((y0, y1, x0, x1))
        v = tile.validity > 0
        want = np.zeros_like(tile.validity)
        want[v] = labels.ravel()[tile.source_indices[v]]
        np.testing.assert_array_equal(tile.validity, valid[y0:y1, x0:x1])
        np.testing.assert_array_equal(want, full[y0:y1, x0:x1])
        boxes.append(
            dict(
                window=i,
                yx_bounds=[y0, y1, x0, x1],
                label_bytes=want.size,
                validity_bytes=tile.validity.size,
            )
        )
    return dict(
        key=KEY,
        upstream=PIN,
        source_shape=list(source_shape),
        target_shape=list(target_shape),
        threshold_um=distance,
        full_pixels=int(full.size),
        active_source_pixels=int(np.count_nonzero(labels)),
        official_full_labels_sha256=hashlib.sha256(full.tobytes()).hexdigest(),
        official_full_validity_sha256=hashlib.sha256(valid.tobytes()).hexdigest(),
        matched_windows=boxes,
        matched_label_bytes=sum(r["label_bytes"] for r in boxes),
        matched_validity_bytes=sum(r["validity_bytes"] for r in boxes),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inkrelay", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    d = run(a.inkrelay, a.cache, a.upstream)
    doc = json.dumps(d, indent=2) + "\n"
    with a.out.open("x") as h:
        h.write(doc)
    print(doc, end="")
