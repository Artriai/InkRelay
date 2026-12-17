"""Conservative sparse gating of the official no-seam categorical transfer.

For the pinned native transfer, a target with no mapped source label bits is
all-zero even when its geometric validity would be nonzero. This module skips
only such tiles for labels, not for validity/distance exports.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from official_transfer_comparison import PIN, build, mount, read, surfaces

CHUNK = 512
SYS_MAX = 200000


def guarded_bounds(begin, end, stored, canvas):
    # pixelCenter in sampling_math.hpp; include both linear neighbors.
    # Two vertices extra on each end cover FP32 rounding and edge clamping.
    x = (np.array([begin + 0.5, end - 0.5]) * stored) / canvas
    a = max(0, min(stored - 1, int(np.floor(x[0])) - 2))
    b = max(a + 1, min(stored, int(np.floor(x[1])) + 4))
    return a, b


def target_boxes(shape):
    h, w = shape
    return [
        (y, min(y + CHUNK, h), x, min(x + CHUNK, w))
        for y in range(0, h, CHUNK)
        for x in range(0, w, CHUNK)
    ]


def plan_tiles(native, keys, old_shape, new_shape):
    shape = np.asarray(old_shape, dtype=int)
    if np.any(shape > SYS_MAX) or max(new_shape) > SYS_MAX:
        raise ValueError("Unvalidated very large label chart")
    impl = native.sampler
    if any(a.size for a in impl.arrays[8:11]) or impl.offset != (0.0, 0.0):
        raise ValueError("This gate permits no seam fill and zero label offset only")
    py, px, valid = impl.arrays[5:8]
    if py.ndim != 2 or px.shape != py.shape or valid.shape != py.shape:
        raise ValueError("Invalid upstream stored UV fields")
    sg = np.asarray(impl.arrays[3].shape[1:3], dtype=int)
    tg = np.asarray(py.shape, dtype=int)
    if (
        np.any(sg < 2)
        or np.any(tg < 2)
        or np.any(sg > shape)
        or np.any(tg > np.asarray(new_shape))
    ):
        raise ValueError("Unsupported stored/full grid ratio")
    # Broad envelopes, not nearest-vertex guesses.
    if np.any(
        valid
        & (
            ~np.isfinite(py)
            | ~np.isfinite(px)
            | (py < -1)
            | (px < -1)
            | (py > sg[0])
            | (px > sg[1])
        )
    ):
        raise ValueError("Unexpected out-of-mesh UV coordinates")
    sh = (shape + CHUNK - 1) // CHUNK
    integral = np.zeros(tuple(sh + 1), np.int32)
    for j, i in keys:
        if not (0 <= j < sh[0] and 0 <= i < sh[1]):
            raise ValueError("Input sparse chunk outside source label canvas")
        integral[j + 1, i + 1] = 1
    integral = np.cumsum(np.cumsum(integral, axis=0), axis=1)
    out = []
    for y0, y1, x0, x1 in target_boxes(new_shape):
        c, d = guarded_bounds(y0, y1, tg[0], new_shape[0])
        e, f = guarded_bounds(x0, x1, tg[1], new_shape[1])
        box = np.s_[c:d, e:f]
        ok = valid[box]
        if not ok.any():
            continue
        a, b = py[box][ok], px[box][ok]
        if not a.size:
            continue
        # Official label_index uses (mapped UV)*label_size/stored_size, floors.
        # At widths <=200000 the eight-pixel guard dominates the error of the
        # 2D float32 convex-combination operations and two rescaling operations.
        lo = np.maximum(
            0,
            np.floor(np.array([a.min(), b.min()], float) * shape / sg - 8).astype(int)
            // CHUNK,
        )
        hi = np.minimum(
            sh,
            np.floor(np.array([a.max(), b.max()], float) * shape / sg + 8).astype(int)
            // CHUNK
            + 1,
        )
        if np.any(hi <= lo):
            continue
        j, i = lo
        r, s = hi
        if integral[r, s] - integral[j, s] - integral[r, i] + integral[j, i] > 0:
            out.append((y0, y1, x0, x1))
    return out


def sparse_read(masks, source_indices, valid):
    out = np.zeros(source_indices.shape, np.uint8)
    live = valid > 0
    if not live.any():
        return out
    ids = source_indices[live]
    if ids.min() < 0 or ids.max() >= np.prod(masks.shape):
        raise ValueError("Official source index outside label canvas")
    width = masks.shape[1]
    yy, xx = ids // width, ids % width
    j, i = yy // CHUNK, xx // CHUNK
    v = np.zeros(len(ids), np.uint8)
    tile_cols = (width + CHUNK - 1) // CHUNK
    identifiers = j * tile_cols + i
    occupied = set(masks.keys)
    for ident in np.unique(identifiers):
        J, I = divmod(int(ident), int(tile_cols))
        sel = identifiers == ident
        if (J, I) in occupied:
            v[sel] = masks.tile(int(J), int(I))[yy[sel] % CHUNK, xx[sel] % CHUNK]
    out[live] = v
    return out


def trial(key, bundle, cache, *, full=True, export=None):
    from relay import Masks

    d = read(bundle / "catalog.json")[key]
    if (
        read(bundle / "evidence/source_flags.json")[key]["suspected_mesh_disagreement"]
        is True
    ):
        raise ValueError("Do not benchmark warned source")
    ih = {r["path"]: r["sha256"] for r in read(bundle / "inputs.json")["files"]}
    before = time.perf_counter()
    native, old_shape, new_shape, threshold = build(d, cache, surfaces(d, cache, ih))
    init_seconds = time.perf_counter() - before
    m = Masks(d, cache)
    before = time.perf_counter()
    tiles = target_boxes(new_shape)
    scheduled = set(plan_tiles(native, m.keys, old_shape, new_shape))
    plan_seconds = time.perf_counter() - before

    def main(sparse):
        actual_zero_skips = 0
        live = 0
        h = hashlib.sha256()
        t = time.perf_counter()
        for a, b, c, d in tiles:
            if sparse and (a, b, c, d) not in scheduled:
                code = np.zeros((b - a, d - c), np.uint8)
            else:
                r = native.rasterize((a, b, c, d))
                code = sparse_read(m, r.source_indices, r.validity)
            if not sparse and (a, b, c, d) not in scheduled:
                if np.any(code):
                    raise AssertionError(
                        "A skipped tile actually contains a nonzero label"
                    )
                actual_zero_skips += 1
            live += np.count_nonzero(code)
            h.update(code.tobytes())
        return dict(
            digest=h.hexdigest(),
            nonzero=int(live),
            seconds=time.perf_counter() - t,
            independently_zero_skipped_tiles=actual_zero_skips,
        )

    sparse = main(True)
    dense = None
    if full:
        dense = main(False)
        assert (
            dense["digest"] == sparse["digest"]
            and dense["nonzero"] == sparse["nonzero"]
        )
    exported = None
    if export is not None:
        from sparse_export import write_native_masks

        exported = write_native_masks(
            export / key, key, d, new_shape, native, m, scheduled, threshold
        )
    return dict(
        export=exported,
        key=key,
        sample=d["sample"],
        old_shape=list(old_shape),
        new_shape=list(new_shape),
        native_threshold_um=threshold,
        total_tiles=len(tiles),
        retained_tiles=len(scheduled),
        candidate_tile_coordinates=[[y//CHUNK, x//CHUNK] for y, _, x, _ in sorted(scheduled)],
        total_pixels=int(np.prod(new_shape)),
        examined_label_pixels=sum((b - a) * (d - c) for a, b, c, d in scheduled),
        native_prepare_seconds=init_seconds,
        sparse_plan_seconds=plan_seconds,
        sparse=sparse,
        dense=dense,
        comparison_verified=(dense is not None),
        omitted_geometry_validity_and_distance=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--inkrelay", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--keys", nargs="+", default=["0139_2", "0139_29"])
    p.add_argument("--sparse-only", action="store_true")
    p.add_argument("--export-dir", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    mount(a.upstream.resolve())
    sys.path.insert(0, str(a.inkrelay.resolve()))
    rows = []
    for k in a.keys:
        r = trial(k, a.inkrelay, a.cache, full=not a.sparse_only, export=a.export_dir)
        rows.append(r)
        print(json.dumps(r, allow_nan=False), flush=True)
    with a.out.open("x") as f:
        json.dump(dict(upstream_pin=PIN, records=rows), f, indent=2, allow_nan=False)
        f.write("\n")
