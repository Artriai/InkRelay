"""Export independently counted native sparse labels, retaining proven zeros."""

import json
from pathlib import Path

import numpy as np


def write_native_masks(out, key, d, shape, native, masks, selected, threshold_um, *, mode="sparse", gather=None):
    """Writes only proven candidate tiles. Does not emit geometric validity."""
    from relay import emit, initialize
    from verify import verify

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    target = out / key
    initialize(target, np.asarray(shape), d["um"], masks.names)
    n = np.zeros(len(masks.names), dtype="i8")
    from sparse_official import sparse_read

    for y0, y1, x0, x1 in sorted(selected):
        r = native.rasterize((y0, y1, x0, x1))
        code = (sparse_read(masks, r.source_indices, r.validity) if gather is None else
                gather(r.source_indices, r.validity))
        if not np.any(code):
            continue
        for bit in range(len(n)):
            n[bit] += np.count_nonzero((code & (1 << bit)) != 0)
        padded = np.zeros((512, 512), np.uint8)
        padded[: y1 - y0, : x1 - x0] = code
        emit(target, (y0 // 512, x0 // 512), padded, masks.names)
    rec = dict(
        sample=d["sample"],
        segment=d["segment"],
        source_labels=d["origin"],
        source_render=d["old"],
        target_render=d["new"],
        target_shape_yx=list(shape),
        planes=masks.names,
        target_nonzero_px=list(map(int, n)),
        micrometers_per_pixel=d["um"],
        candidate_tiles=len(selected),
        official_threshold_um=threshold_um,
        method=(
            "Official nearest-triangle UV map and official native CPU rasterizer; no seam fill; "
            + ("conservative zero-label tile pruning" if mode == "sparse" else "exhaustive rasterization")
        ),
        mapping_validity_not_exported=True,
        license="CC BY-NC 4.0",
    )
    (target / "relay.json").write_text(json.dumps(rec, indent=2) + "\n")
    checked = verify(out, with_zarr=True)
    return dict(**rec, verified_stored_chunks=checked["stored_chunks"])
