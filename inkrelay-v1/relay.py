"""Streaming I/O for this release of the Scroll Prize label archive."""

import json
import zlib
from functools import lru_cache
from pathlib import Path

import google_crc32c
import numpy as np
from numcodecs import blosc

from geometry import Chart, Transfer

B = 512


def read(p):
    return json.loads(Path(p).read_text())


def write(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


class Shard:
    """Read only the documented single-shard, 512², uint8, little-endian archive variant."""

    def __init__(self, p):
        p = Path(p)
        meta = read(p / "zarr.json")
        self.shape = np.array(meta["shape"])
        chunk = np.array(meta["chunk_grid"]["configuration"]["chunk_shape"])
        codec = meta["codecs"][0]
        cfg = codec["configuration"]
        if not (
            meta["zarr_format"] == 3
            and meta["data_type"] == "uint8"
            and meta["fill_value"] == 0
            and len(meta["shape"]) == 2
            and np.all(chunk >= self.shape)
            and np.all(chunk % B == 0)
            and codec["name"] == "sharding_indexed"
            and cfg["index_location"] == "end"
            and cfg["chunk_shape"] == [B, B]
            and [x["name"] for x in cfg["codecs"]] == ["bytes", "blosc"]
            and [x["name"] for x in cfg["index_codecs"]] == ["bytes", "crc32c"]
            and cfg["index_codecs"][0]["configuration"]["endian"] == "little"
        ):
            raise ValueError(f"Unsupported Zarr shard layout: {p}")
        h, w = chunk // B
        self.buf = (p / "c/0/0").read_bytes()
        raw = self.buf[-4 - h * w * 16 : -4]
        if len(raw) != h * w * 16 or google_crc32c.value(raw) != int.from_bytes(
            self.buf[-4:], "little"
        ):
            raise OSError(f"Shard index CRC mismatch: {p}")
        self.index = np.frombuffer(raw, "<u8").reshape(h, w, 2)
        self.limit = len(self.buf) - 4 - len(raw)
        self.present = set(
            map(tuple, np.argwhere(self.index[:, :, 0] != np.uint64(2**64 - 1)))
        )

    def tile(self, key):
        if key not in self.present:
            return None
        offset, size = map(int, self.index[key])
        if offset + size > self.limit or size < 16:
            raise OSError("Invalid shard extent")
        b = self.buf[offset : offset + size]
        if int.from_bytes(b[4:8], "little") != B * B:
            raise OSError("Invalid uncompressed block size")
        a = np.frombuffer(blosc.decompress(b), np.uint8).reshape(B, B)
        if np.any((a != 0) & (a != 255)):
            raise ValueError("Expected a binary 0/255 source")
        return a


class Masks:
    """Never merge supervision, positive ink and the optional validation plane."""

    def __init__(self, d, root):
        self.names = d["array_names"]
        if self.names not in (
            ["inklabels", "supervision"],
            ["inklabels", "supervision", "validation"],
        ):
            raise ValueError("Unexpected mask planes")
        self.arrays = [
            Shard(Path(root) / d["origin"] / (a + ".zarr/0")) for a in self.names
        ]
        self.shape = self.arrays[0].shape
        if any(np.any(a.shape != self.shape) for a in self.arrays):
            raise ValueError("Mask size mismatch")
        self.keys = sorted(set.union(*(a.present for a in self.arrays)))
        self.tile = lru_cache(maxsize=80)(self._tile)

    def _tile(self, j, i):
        v = np.zeros((B, B), np.uint8)
        for bit, a in enumerate(self.arrays):
            panel = a.tile((j, i))
            if panel is not None:
                v |= panel & (1 << bit)
        return v

    def counts(self):
        out = []
        for a in self.arrays:
            out.append(sum(np.count_nonzero(a.tile(k)) for k in a.present))
        return list(map(int, out))

    def region(self, lo, hi):
        result = np.zeros(tuple((hi - lo) * B), np.uint8)
        for y in range(lo[0], hi[0]):
            for x in range(lo[1], hi[1]):
                j, i = y - lo[0], x - lo[1]
                result[j * B : j * B + B, i * B : i * B + B] = self.tile(y, x)
        return result


def charts(d, root):
    root = Path(root)
    if any(
        d["target_volume"] not in d[k] for k in ("src_mesh", "dst_mesh", "old", "new")
    ):
        raise ValueError("Old and replacement charts must refer to the same volume")
    a, b = [
        Chart.load(root / d[mesh], read(root / d[role] / "0/.zarray")["shape"][1:])
        for mesh, role in [("src_mesh", "old"), ("dst_mesh", "new")]
    ]
    return Transfer(a, b, d["um"])


def candidate_tiles(masks, tr):
    """Invert the affine seed on non-empty source tiles and allow the full local UV gate."""
    inv = np.linalg.inv(tr.seed[:2])
    pad = (70.0 / tr.um + 3.0) * np.abs(inv).sum(axis=0)
    out = set()
    for ij in masks.keys:
        corners = (np.array(ij) + np.array([[0, 0], [0, 1], [1, 0], [1, 1]])) * B
        t = (corners - tr.seed[2]) @ inv
        lo = np.maximum(0, np.floor((t.min(axis=0) - pad) / B).astype(int))
        hi = np.minimum(
            (tr.dst.shape + B - 1) // B,
            np.floor((t.max(axis=0) + pad) / B).astype(int) + 1,
        )
        for j in range(lo[0], hi[0]):
            for i in range(lo[1], hi[1]):
                out.add((j, i))
    return sorted(out)


def raster(tr, masks, ij, step=16):
    """Pull labels, never smear them. Shared corners and integer nearest-neighbour source samples."""
    if B % step:
        raise ValueError("Control lattice spacing must divide 512")
    base = np.array(ij) * B
    uv, ok = tr.grid(base, step, B)
    if not np.any(ok):
        return None
    good = np.zeros(uv.shape[:2], bool)
    for y in (0, 1):
        for x in (0, 1):
            good[y : y + len(ok), x : x + len(ok)] |= ok
    lo = np.maximum(0, np.floor((uv[good].min(axis=0) - 1) / B).astype(int))
    hi = np.minimum(
        (tr.src.shape + B - 1) // B,
        np.floor((uv[good].max(axis=0) + 1) / B).astype(int) + 1,
    )
    if np.any(hi - lo > 6):
        raise ValueError("Local window too large")
    code = masks.region(lo, hi)
    if not code.any():
        return None
    uv = np.where(good[..., None], uv - lo * B, 0.0)
    i = np.arange(B) // step
    frac = ((np.arange(B) % step) / step).astype(np.float32)
    hit = ok[i[:, None], i[None, :]]
    h, w = np.minimum(B, tr.dst.shape - base)
    hit[h:] = False
    hit[:, w:] = False
    coords = []
    for axis in range(2):
        g = uv[..., axis].astype(np.float32)
        a = g[i, :] + frac[:, None] * (g[i + 1, :] - g[i, :])
        b = a[:, i] + frac[None, :] * (a[:, i + 1] - a[:, i])
        sel = np.floor(b + 0.5).astype(np.int32)
        coords.append(np.clip(sel, 0, code.shape[axis] - 1))
    out = code[tuple(coords)]
    out[~hit] = 0
    return out


def initialize(path, shape, um, names):
    for name in names:
        folder = Path(path) / (name + ".zarr")
        write(folder / ".zgroup", {"zarr_format": 2})
        write(
            folder / ".zattrs",
            {
                "multiscales": [
                    {
                        "version": "0.4",
                        "name": name,
                        "axes": [
                            {"name": v, "type": "space", "unit": "micrometer"}
                            for v in ("y", "x")
                        ],
                        "datasets": [
                            {
                                "path": "0",
                                "coordinateTransformations": [
                                    {"type": "scale", "scale": [um, um]}
                                ],
                            }
                        ],
                    }
                ]
            },
        )
        write(
            folder / "0/.zarray",
            {
                "zarr_format": 2,
                "shape": list(map(int, shape)),
                "chunks": [B, B],
                "dtype": "|u1",
                "filters": None,
                "order": "C",
                "fill_value": 0,
                "dimension_separator": "/",
                "compressor": {"id": "zlib", "level": 3},
            },
        )


def emit(path, ij, code, names):
    j, i = ij
    for bit, name in enumerate(names):
        mask = (code & (1 << bit)) != 0
        if mask.any():
            p = Path(path) / (name + ".zarr") / "0" / str(j) / str(i)
            p.parent.mkdir(exist_ok=True, parents=True)
            p.write_bytes(
                zlib.compress((mask.astype(np.uint8) * 255).tobytes(), level=3)
            )


def run(d, root, path, step=16):
    tr = charts(d, root)
    masks = Masks(d, root)
    if np.any(masks.shape != tr.src.shape):
        raise ValueError("Source masks not in source render frame")
    input_counts = masks.counts()
    if input_counts[:2] != [d["pos"], d["sup"]]:
        raise ValueError("Upstream count mismatch")
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to mix runs in {path}")
    path.mkdir(parents=True)
    initialize(path, tr.dst.shape, tr.um, masks.names)
    all_keys = candidate_tiles(masks, tr)
    totals = np.zeros(8, np.int64)
    for ij in all_keys:
        out = raster(tr, masks, ij, step)
        if out is None or not out.any():
            continue
        totals += np.bincount(out.ravel(), minlength=8)
        emit(path, ij, out, masks.names)
    counts = [
        int(totals[(np.arange(8) & (1 << i)) != 0].sum())
        for i in range(len(masks.names))
    ]
    meta = {
        "sample": d["sample"],
        "segment": d["segment"],
        "volume": d["target_volume"],
        "source_labels": d["origin"],
        "source_render": d["old"],
        "target_render": d["new"],
        "source_mesh": d["src_mesh"],
        "target_mesh": d["dst_mesh"],
        "source_shape_yx": tr.src.shape.tolist(),
        "target_shape_yx": tr.dst.shape.tolist(),
        "micrometers_per_pixel": tr.um,
        "source_registration": d["reg"],
        "control_step_px": step,
        "target_to_source_affine_yx": tr.seed.tolist(),
        "planes": masks.names,
        "source_nonzero_px": input_counts,
        "target_nonzero_px": counts,
        "target_positive_and_supervised": int(totals[3] + totals[7]),
        "target_positive_outside_supervision": int(totals[1] + totals[5]),
        "target_supervision_validation_intersection": int(totals[6] + totals[7])
        if len(masks.names) > 2
        else None,
        "candidate_tiles": len(all_keys),
        "license": "CC BY-NC 4.0",
        "provenance": "Vesuvius Challenge. Geometry-only nearest-neighbour transfer, not new annotations. See DATA.md.",
    }
    write(path / "relay.json", meta)
    return meta
