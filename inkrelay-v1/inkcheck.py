"""Secondary proxy: old reviewed labels vs a public T2 ink model. No model is used by relay."""

import zlib
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from ctcheck import pull_uv
from geometry import Transfer, apply
from relay import B, Masks, charts


def calc(hist):
    bg, ink = hist
    nb, ni = bg.sum(), ink.sum()
    return {
        "n": int(nb + ni),
        "ink": int(ni),
        "auc": float(
            np.sum((np.cumsum(bg) - 0.5 * bg) * ink) / max(1.0, float(nb) * ni)
        ),
        "mean_gap": float(
            ink @ np.arange(256) / max(ni, 1) - bg @ np.arange(256) / max(nb, 1)
        ),
        "recall128": float(ink[128:].sum() / max(ni, 1)),
        "specificity128": float(bg[:128].sum() / max(nb, 1)),
    }


def accumulate(h, b, p):
    scores = np.clip(np.rint(p).astype(int), 0, 255)
    h += np.bincount(scores + 256 * b.astype(int), minlength=512).reshape(2, 256)


def proxy(k, d, root, out):
    src = Masks(d, root)
    maps = charts(d, root)
    reverse = Transfer(maps.dst, maps.src, maps.um)
    assert d["sample"] == "PHerc1667"
    preds = []
    for tag, chart in [("ink_r1", maps.src), ("ink_t2", maps.dst)]:
        with Image.open(Path(root) / d[tag]) as im:
            a = np.asarray(im.convert("L")).copy()
        if np.any(abs(np.asarray(a.shape) - chart.shape / 8) > 1.0):
            raise ValueError(f"Wrong proxy scale for {tag}")
        preds.append(a)
    a, b = preds
    stats = {
        name: np.zeros((2, 256), np.int64)
        for name in ("original", "identity", "resize", "affine", "relay", "export")
    }
    eligible = valid = 0
    # 1/64 systematic spatial sample: one old-frame pixel per 8×8 tile.
    for j, i in src.keys:
        tile = src.tile(j, i)[4::8, 4::8]
        active = tile & 2 != 0
        if not active.any():
            continue
        points = np.argwhere(active) * 8 + 4 + [j * B, i * B]
        labels = (tile[active] & 1) != 0
        new, good = pull_uv(reverse, points)
        methods = {
            "identity": points,
            "resize": (points + 0.5) * maps.dst.shape / maps.src.shape - 0.5,
            "affine": apply(points, reverse.seed),
            "relay": new,
            "original": points,
        }
        for name, pos in methods.items():
            img = a if name == "original" else b
            xy = (pos + 0.5) / 8 - 0.5
            good &= np.all((xy >= 0) & (xy <= np.array(img.shape) - 1.0), axis=1)
        eligible += len(good)
        valid += int(good.sum())
        for name, pos in methods.items():
            img = a if name == "original" else b
            values = ndi.map_coordinates(img, ((pos[good] + 0.5) / 8 - 0.5).T, order=1)
            accumulate(stats[name], labels[good], values)
    # This second calculation uses the released transformed masks themselves, not the inverse diagnostic.
    folder = Path(out) / k
    for p in sorted((folder / "supervision.zarr/0").glob("[0-9]*/[0-9]*")):
        j, i = int(p.parent.name), int(p.name)

        def take(q):
            return np.frombuffer(zlib.decompress(q.read_bytes()), np.uint8).reshape(
                B, B
            )[4::8, 4::8]

        active = take(p) > 0
        if not active.any():
            continue
        q = folder / "inklabels.zarr/0" / str(j) / str(i)
        labels = (take(q)[active] > 0) if q.is_file() else np.zeros(active.sum(), bool)
        xy = np.argwhere(active) + np.array([j, i]) * (B // 8) + 0.0625
        good = np.all(xy < np.array(b.shape) - 1, axis=1)
        values = ndi.map_coordinates(b, xy[good].T, order=1)
        accumulate(stats["export"], labels[good], values)
    return {
        "key": k,
        "sampled_source": eligible,
        "paired": valid,
        **{key: calc(hist) for key, hist in stats.items()},
    }
