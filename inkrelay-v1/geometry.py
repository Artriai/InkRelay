"""Surface-to-surface transfer in the same CT voxel frame, with fail-closed checks."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile


def inner(a, b):
    return np.einsum("ij,ij->i", a, b)


def norm(a):
    return np.sqrt(inner(a, a))


def normal(dy, dx):
    v = np.cross(dy, dx)
    return v / np.maximum(norm(v)[:, None], 1e-9)


@dataclass
class Chart:
    xyz: np.ndarray
    scale: np.ndarray
    shape: np.ndarray

    @classmethod
    def load(cls, folder, pixels):
        p = Path(folder)
        meta = json.loads((p / "meta.json").read_text())
        if meta.get("format") != "tifxyz":
            raise ValueError(f"Not tifxyz: {p}")
        s = np.asarray(meta["scale"], np.float64)[::-1]
        if s.shape != (2,) or not np.all(np.isfinite(s) & (s > 0)):
            raise ValueError("Invalid tifxyz scale")
        xyz = np.stack([tifffile.imread(p / (a + ".tif")) for a in "xyz"], -1).astype(
            np.float32, copy=False
        )
        if xyz.ndim != 3 or min(xyz.shape[:2]) < 2:
            raise ValueError("Expected three scalar TIFF grids")
        shape = np.asarray(pixels, dtype=np.int64)
        if np.any(abs(np.array(xyz.shape[:2]) / s - shape) > 1.05):
            raise ValueError(f"Render and mesh disagree: {p}")
        return cls(xyz, s, shape)

    def frame(self, uv):
        """Bilinear point and physical tangents; uv is an (N,2) array in raster Y,X."""
        coord = uv * self.scale
        ij = np.minimum(
            np.maximum(np.floor(coord).astype(np.int64), 0),
            np.array(self.xyz.shape[:2]) - 2,
        )
        y, x = ij.T
        fy, fx = np.clip(coord - ij, 0.0, 1.0).T
        g = self.xyz
        a, b, c, d = [
            g[y + i, x + j].astype(np.float64)
            for i, j in ((0, 0), (1, 0), (0, 1), (1, 1))
        ]
        valid = np.all((coord >= 0) & (coord <= np.array(g.shape[:2]) - 1), axis=1) & (
            np.minimum.reduce([a, b, c, d]).min(axis=1) > 0
        )
        cross = a - b - c + d
        ydiff = b - a + fx[:, None] * cross
        xdiff = c - a + fy[:, None] * cross
        point = a + fy[:, None] * ydiff + fx[:, None] * (c - a)
        dy, dx = ydiff * self.scale[0], xdiff * self.scale[1]
        for v in (dy, dx):
            vv = inner(v, v)
            valid &= (vv > 0.25**2) & (vv < 2.7**2)
        valid &= norm(np.cross(dy, dx)) > 0.20
        return point, dy, dx, valid

    def closest(self, p, start, iterations):
        """Local Gauss-Newton projection. A step never travels more than 0.8 mesh cells/axis."""
        q = start.copy()
        for _ in range(iterations):
            x, dy, dx, valid = self.frame(q)
            e = p - x
            yy, xx, yx, ry, rx = (
                inner(dy, dy),
                inner(dx, dx),
                inner(dy, dx),
                inner(e, dy),
                inner(e, dx),
            )
            det = np.maximum(yy * xx - yx * yx, 1e-10)
            step = (
                np.column_stack((ry * xx - rx * yx, rx * yy - ry * yx)) / det[:, None]
            )
            step = np.nan_to_num(step, nan=0.0)
            q += np.clip(step, -0.8 / self.scale, 0.8 / self.scale)
        x, dy, dx, valid = self.frame(q)
        return q, x, dy, dx, valid


def apply(q, m):
    return q @ m[:2] + m[2]


def initialise(dst, src, um):
    """Robust, geometry-only affine seed. No image intensities or labels enter this fit."""
    ext = (np.array(dst.xyz.shape[:2]) - 1) / dst.scale
    ij = np.mgrid[0.025:0.975:36j, 0.025:0.975:36j].reshape(2, -1).T * ext
    xyz, dy, dx, ok = dst.frame(ij)
    initial = (ij + 0.5) * src.shape / dst.shape - 0.5
    q, x, sy, sx, good = src.closest(xyz, initial, 9)
    keep = (
        ok
        & good
        & (norm(x - xyz) * um < 35)
        & (inner(normal(sy, sx), normal(dy, dx)) > 0.75)
    )
    keep &= norm(q - initial) * um < 240.0
    if keep.sum() < 40:
        raise ValueError("Insufficient support for a same-chart fit")
    ix = np.column_stack((ij[keep], np.ones(keep.sum())))
    target = q[keep]
    fit = np.ones(len(ix), bool)
    for _ in range(5):
        m = np.linalg.lstsq(ix[fit], target[fit], rcond=None)[0]
        err = norm(ix @ m - target)
        fit = err <= np.percentile(err, 85)
    if np.linalg.norm(m[:2] - np.eye(2)) > 0.12 or np.percentile(err, 75) * um > 55:
        raise ValueError("Not a nearby re-registration of the same UV chart")
    return m


class Transfer:
    """Pull a source annotation onto a replacement surface in the SAME physical scan."""

    def __init__(self, src, dst, um):
        self.src, self.dst, self.um = src, dst, float(um)
        self.seed = initialise(dst, src, self.um)

    def project(self, yx):
        p, ty, tx, valid = self.dst.frame(yx)
        initial = apply(yx, self.seed)
        q, x, sy, sx, good = self.src.closest(p, initial, 4)
        valid &= good
        n = normal(sy, sx)
        dist = norm(x - p) * self.um
        z = inner(p - x, n)
        valid &= (dist <= 25.0) & (inner(n, normal(ty, tx)) >= 0.88)
        valid &= norm(q - initial) * self.um <= 70.0
        back, _, _, _, ok = self.dst.closest(x, yx, 2)
        cycle = norm(back - yx) * self.um
        valid &= ok & (cycle <= 6.0)
        valid &= np.all((q >= 0) & (q < self.src.shape - 0.5), axis=1)
        return q, valid, dist, cycle, z

    def grid(self, base, step=12, width=512):
        # The extra node spans the right/bottom edge. Cells require all four passing nodes.
        axis = np.arange(0, width + step, step, dtype=np.float64)
        yx = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1) + base
        uv, ok, dist, cycle, z = self.project(yx.reshape(-1, 2))
        uv = uv.reshape(*yx.shape)
        ok = ok.reshape(yx.shape[:2])
        good = ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:]
        # Bound both finite-difference Jacobians and reject folded or strongly stretched cells.
        dy = (uv[1:] - uv[:-1]) / step
        dx = (uv[:, 1:] - uv[:, :-1]) / step
        for y, x in (
            (dy[:, :-1], dx[:-1, :]),
            (dy[:, 1:], dx[1:, :]),
            (dy[:, 1:], dx[:-1, :]),
            (dy[:, :-1], dx[1:, :]),
        ):
            det = y[..., 0] * x[..., 1] - y[..., 1] * x[..., 0]
            good &= (
                (det > 0.55)
                & (det < 1.7)
                & (np.sum(y * y, axis=-1) < 2.25)
                & (np.sum(x * x, axis=-1) < 2.25)
            )
        return uv, good
