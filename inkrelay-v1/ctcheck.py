"""An intensity-only cross-check on physical re-registration, not an ink-accuracy test."""

from itertools import product
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
from numcodecs import blosc

from geometry import apply
from relay import charts, read


def ct_patch(d, which, center, pad, root):
    factor = 1 if d["um"] > 5 else 4
    centroid = np.asarray(center)
    if which == "old":
        old, new = [
            np.array(read(Path(root) / d[role] / "0/.zarray")["shape"][1:])
            for role in ("old", "new")
        ]
        centroid = (centroid + 0.5) * old / new - 0.5
    start, stop = (
        np.floor((centroid - pad) / 128).astype(int),
        np.floor((centroid + pad) / 128).astype(int),
    )
    shape = read(Path(root) / d[which] / "0/.zarray")["shape"]
    x = np.zeros((shape[0], *((stop - start + 1) * 128)), np.uint8)
    for y, c in product(range(start[0], stop[0] + 1), range(start[1], stop[1] + 1)):
        level = 0 if factor == 1 else 2
        m = read(Path(root) / d[which] / str(level) / ".zarray")
        assert m["chunks"] == [shape[0], 128, 128] and m["dtype"] == "|u1"
        key = (
            d[which]
            + str(level)
            + "/"
            + m.get("dimension_separator", ".").join(map(str, [0, y, c]))
        )
        raw = (Path(root) / key).read_bytes()
        if m["compressor"] is not None:
            assert m["compressor"]["id"] == "blosc"
            raw = blosc.decompress(raw)
        arr = np.frombuffer(raw, np.uint8).reshape(-1, 128, 128)
        yy, xx = (np.array([y, c]) - start) * 128
        x[:, yy : yy + 128, xx : xx + 128] = arr
    lo = np.floor(centroid).astype(int) - pad + 2
    yy, xx = lo - start * 128
    return x[:, yy : yy + pad * 2 - 3, xx : xx + pad * 2 - 3].astype(np.float32), lo


def pull_uv(tr, yx):
    """Evaluate the exact same 16 pixel acceptance lattice used for the migrated masks."""
    step = 16
    lo = np.floor(yx.min(0) / step) * step
    width = int(np.ceil(np.max(yx.max(0) - lo) / step) * step)
    nodes, ok = tr.grid(lo, step, width + step)
    i = (yx - lo) / step
    y, x = np.floor(i).astype(int).T
    uv = np.array(
        [ndi.map_coordinates(a, i.T, order=1) for a in np.moveaxis(nodes, 2, 0)]
    ).T
    return uv, ok[y, x]


def ncc(a, b):
    u = a.astype(float) - float(np.mean(a))
    v = b.astype(float) - float(np.mean(b))
    return float(np.sum(u * v) / max(1e-12, np.sqrt(np.sum(u * u) * np.sum(v * v))))


def fixture(d, tr, center, root):
    src, src_lo = ct_patch(d, "old", center, 40, root)
    dst, dst_lo = ct_patch(d, "new", center, 20, root)
    factor = 1 if d["um"] > 5 else 4
    tmp = np.mgrid[-14:14, -14:14].reshape(2, -1).T + center
    target = (tmp + 0.5) * factor - 0.5
    uv, accepted = pull_uv(tr, target)
    guess = (target + 0.5) * tr.src.shape / tr.dst.shape - 0.5
    affine = apply(target, tr.seed)
    roi_src = [(a + 0.5) / factor - 0.5 - src_lo for a in (guess, affine, uv)]
    roi_dst = tmp - dst_lo
    return {
        "src": src.astype("u1"),
        "dst": dst.astype("u1"),
        "factor": factor,
        "roi_src": np.array(roi_src),
        "roi_dst": roi_dst,
        "accepted": accepted,
    }


def score_patch(d, tr, center, root, return_images=False):
    return evaluate(**fixture(d, tr, center, root), return_images=return_images)


def evaluate(src, dst, factor, roi_src, roi_dst, accepted, return_images=False):
    src = src.astype(np.float32)
    dst = dst.astype(np.float32)
    factor = int(factor)
    # All comparisons see exactly the same physical support.
    valid = accepted.copy()
    for yx in roi_src:
        valid &= np.all((yx >= 1.0) & (yx < np.array(src.shape[1:]) - 2.0), axis=1)
    if np.sum(valid) < 0.8 * len(valid):
        return {"result": "insufficient map coverage", "fraction": float(valid.mean())}

    def filt(a):
        return a - ndi.gaussian_filter(a, (0, 1.2, 1.2), radius=(0, 3, 3))

    ctx = ndi.gaussian_filter1d(filt(src), max(0.35, factor * 0.32), axis=0)
    cty = ndi.gaussian_filter1d(filt(dst), max(0.35, factor * 0.32), axis=0)
    reference = cty[:, roi_dst[:, 0], roi_dst[:, 1]]
    margin = 4 * factor
    if np.mean(dst[:, roi_dst[:, 0], roi_dst[:, 1]] > 0) < 0.9:
        return {"result": "masked CT", "fraction": float(valid.mean())}
    # Let every XY method choose its own single best integer depth lag, never a per-pixel warp.
    row = {
        "result": "ok",
        "fraction": float(valid.mean()),
        "median_shift_px": float(
            np.median(
                np.linalg.norm(roi_src[0][valid] - roi_src[2][valid], axis=1) * factor
            )
        ),
    }
    images = {}
    for name, r in zip(("resize", "affine", "relay"), roi_src):
        zz = np.broadcast_to(np.arange(len(ctx))[:, None], (len(ctx), len(r)))
        bb = ndi.map_coordinates(
            ctx,
            (
                zz,
                np.broadcast_to(r[:, 0], zz.shape),
                np.broadcast_to(r[:, 1], zz.shape),
            ),
            order=1,
        )
        best = (-2.0, None)
        for lag in range(-margin, margin + 1):
            offset = bb[margin + lag : len(ctx) - margin + lag, valid]
            score = ncc(reference[margin:-margin, valid], offset)
            if lag == 0:
                row[name + "_zero"] = score
            if score > best[0]:
                best = (score, lag)
        row[name], row[name + "_lag"] = best
        if return_images:
            images[name] = bb[margin + best[1] : len(ctx) - margin + best[1]].reshape(
                -1, 28, 28
            )
    if return_images:
        images["t2"] = reference[margin:-margin].reshape(-1, 28, 28)
        return row, images
    return row


def run_ct(g, p, root):
    rows = []
    for k, d in g.items():
        tr = charts(d, root)
        for i, c in enumerate(p[k]):
            row = score_patch(d, tr, c, root)
            rows.append({"key": k, "index": i, "center": c, **row})
    return rows
