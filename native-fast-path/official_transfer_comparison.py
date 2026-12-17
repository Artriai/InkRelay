"""Add the actual organizer nearest-triangle/CPU-rasterizer baseline.

Use the same five preselected catalog rows and real held-out CT volumes.
Neither method sees CT intensity when estimating a mapping. No training.
"""

import argparse
import hashlib
import importlib.machinery as machinery
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from types import ModuleType

import numpy as np
import tifffile
from scipy import ndimage as ndi

# One row, in frozen catalog order, per physical specimen before looking at scores.
KEYS = ("0009B_3", "0139_2", "0500P2_26", "0841_0", "1667_0")
PIN = "3f7e0de539003b2391d99851cb9a84391cb2dbb9"


def read(p):
    return json.loads(p.read_bytes())


def mount(source):
    got = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if got != PIN:
        raise RuntimeError("Incorrect pinned official checkout")
    subprocess.run(["git", "-C", str(source), "diff", "--no-ext-diff", "--quiet", "HEAD", "--", "vc_reader", "vesuvius/src/vesuvius"], check=True)

    stem = source / "vesuvius/src/vesuvius"
    for n in ("vesuvius",):
        assert n not in sys.modules
        m = ModuleType(n)
        m.__path__ = [str(stem)]
        m.__spec__ = machinery.ModuleSpec(n, loader=None, is_package=True)
        m.__spec__.submodule_search_locations = m.__path__
        m.__package__ = n
        sys.modules[n] = m


def surfaces(d, cache, input_hashes):
    from vesuvius.tifxyz_label_transfer.core import Surface

    out = []
    for which in ("src_mesh", "dst_mesh"):
        fields = []
        for name in ("x.tif", "y.tif", "z.tif", "meta.json"):
            asset = Path(cache) / (d[which] + name)
            with asset.open("rb") as f:
                assert (
                    hashlib.file_digest(f, "sha256").hexdigest()
                    == input_hashes[d[which] + name]
                )
            if name.endswith(".tif"):
                fields.append(tifffile.imread(asset))
            else:
                scale = tuple(read(asset)["scale"])[::-1]
        out.append(Surface(*fields, scale_yx=scale, name=which))
    return out


def build(d, cache, surfs, threshold_um=None):
    from vesuvius.tifxyz_label_transfer.core import (
        SurfaceMapper,
        automatic_max_distance,
    )
    from vesuvius.tifxyz_label_transfer.native import NativeRasterizer

    src, tgt = surfs
    scale = d["um"]
    distance = (
        automatic_max_distance(tgt) if threshold_um is None else threshold_um / scale
    )
    ss, ts = [
        tuple(read(cache / d[role] / "0/.zarray")["shape"][1:])
        for role in ("old", "new")
    ]
    mapper = SurfaceMapper(src, nearest_vertices=8, vertex_index="kdtree")
    y, x, _dist, valid = mapper.build_target_uv_map(
        tgt, max_distance=distance, query_batch_size=32768, workers=2
    )
    ras = NativeRasterizer(
        target_fields=(tgt.x, tgt.y, tgt.z),
        target_valid=tgt.valid,
        uv_rows=y,
        uv_cols=x,
        uv_valid=valid,
        source_fields=(mapper.tx, mapper.ty, mapper.tz),
        source_valid=src.valid,
        label_shape=ss,
        output_shape=ts,
        label_offset_yx=(0.0, 0.0),
        max_distance=distance,
    )
    return ras, ss, ts, float(distance * scale)


def corners(q):
    po = np.floor(q).astype("i8")
    f = q - po
    neighbors = po[None] + np.array([[0, 0], [0, 1], [1, 0], [1, 1]])[:, None]
    weight = np.stack(
        (
            (1 - f[:, 0]) * (1 - f[:, 1]),
            (1 - f[:, 0]) * f[:, 1],
            f[:, 0] * (1 - f[:, 1]),
            f[:, 0] * f[:, 1],
        )
    )
    return neighbors, weight


def lookup_native(raster, nb, weights, source_shape, target_shape):
    lo = nb.min((0, 1))
    hi = nb.max((0, 1)) + 1
    assert np.all(lo >= 0) and np.all(hi <= target_shape)
    full = raster.rasterize(tuple(map(int, (lo[0], hi[0], lo[1], hi[1]))))
    py, px = (nb - lo).transpose(2, 0, 1)
    ids = full.source_indices[py, px]
    covered = full.validity[py, px] == 255
    accept = np.all(covered | (weights == 0), axis=0)
    ix = np.where(covered, ids, 0)
    q = np.stack((ix // source_shape[1], ix % source_shape[1]), axis=-1)
    return np.sum(q * weights[..., None], axis=0), accept


def lookup_relay(transfer, nb, weights):
    from ctcheck import pull_uv

    # Same output lattice and nearest-pixel categorical lookup for both methods.
    q, ok = pull_uv(transfer, nb.reshape(-1, 2))
    q = np.floor(q + 0.5).reshape(nb.shape)
    ok = ok.reshape(weights.shape)
    return np.sum(q * weights[..., None], axis=0), np.all(ok | (weights == 0), axis=0)


def evaluate(f, positions, accept):
    factor = int(f["factor"])
    src, dst = map(np.float32, (f["src"], f["dst"]))
    valid = accept.copy()
    for q in positions:
        valid &= np.all((q >= 1) & (q < np.array(src.shape[1:]) - 2), axis=1)
    out = {"common_xy": int(valid.sum()), "xy_total": int(len(valid))}
    if valid.mean() < 0.80:
        return out | {"scoreable": False}

    def filt(a):
        return ndi.gaussian_filter1d(
            a - ndi.gaussian_filter(a, (0, 1.2, 1.2), radius=(0, 3, 3)),
            max(0.35, factor * 0.32),
            axis=0,
        )

    old = filt(src)
    new = filt(dst)
    y, x = f["roi_dst"][valid].T
    z = 4 * factor
    ref = new[z:-z, y, x].ravel().astype(float)
    ref -= ref.mean()
    zz = np.broadcast_to(np.arange(len(old))[:, None], (len(old), len(y)))
    score = []
    for q in positions:
        p = q[valid]
        val = ndi.map_coordinates(
            old,
            (
                zz,
                np.broadcast_to(p[:, 0], zz.shape),
                np.broadcast_to(p[:, 1], zz.shape),
            ),
            order=1,
        )
        obj = []
        for lag in range(-z, z + 1):
            w = val[z + lag : len(old) - z + lag].ravel().astype(float)
            w -= w.mean()
            r = (ref @ w) / max(1e-12, float(np.linalg.norm(ref) * np.linalg.norm(w)))
            obj.append(float(r))
        at = int(np.argmax(obj))
        score.append(dict(best=obj[at], lag=int(at - z), zero=obj[z]))
    return out | {"scoreable": True, "native": score[0], "relay": score[1]}


def assay(key, bundle, cache, threshold=None):
    from relay import charts

    d = read(bundle / "catalog.json")[key]
    assert (
        read(bundle / "evidence/source_flags.json")[key]["suspected_mesh_disagreement"]
        is not True
    )
    plan = read(bundle / "ctplan.json")[key]
    inp = {r["path"]: r["sha256"] for r in read(bundle / "inputs.json")["files"]}
    surfaces_ab = surfaces(d, cache, inp)
    native_raw = build(d, cache, surfaces_ab, threshold)
    native, ss, ts, distance = native_raw
    tr = charts(d, cache)
    rows = []
    capsule = {}
    for i, center in enumerate(plan):
        fpath = bundle / "evidence/windows" / f"{key}-{i}.npz"
        with np.load(fpath, allow_pickle=False) as obj:
            f = dict(obj)
        factor = int(f["factor"])
        target = (
            (np.mgrid[-14:14, -14:14].reshape(2, -1).T + center) + 0.5
        ) * factor - 0.5
        resize = (target + 0.5) * np.asarray(ss) / np.asarray(ts) - 0.5
        src_origin = (resize[0] + 0.5) / factor - 0.5 - f["roi_src"][0, 0]
        assert np.max(np.abs(src_origin - np.rint(src_origin))) < 1e-5
        src_origin = np.rint(src_origin).astype(int)
        nb, w = corners(target)
        native_yx, native_ok = lookup_native(native, nb, w, ss, ts)
        relay_yx, relay_ok = lookup_relay(tr, nb, w)
        p = [(v + 0.5) / factor - 0.5 - src_origin for v in (native_yx, relay_yx)]
        metric = evaluate(f, p, native_ok & relay_ok)
        rows.append(
            dict(
                key=key,
                index=i,
                sample=d["sample"],
                max_distance_um=distance,
                official_measured_xy=int(native_ok.sum()),
                inkrelay_measured_xy=int(relay_ok.sum()),
                **metric,
            )
        )
        for nm, val in (
            ("native_uv", p[0]),
            ("relay_uv", p[1]),
            ("native_ok", native_ok),
            ("relay_ok", relay_ok),
        ):
            capsule[f"{key}_{i}_{nm}"] = val
    return rows, capsule


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inkrelay", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--keys", nargs="+", choices=KEYS, default=KEYS)
    p.add_argument("--threshold-um", type=float)
    args = p.parse_args()
    mount(args.upstream.resolve())
    sys.path.insert(0, str(args.inkrelay.resolve()))
    result = []
    sets = {}
    for k in args.keys:
        print("Official native baseline:", k, flush=True)
        a, b = assay(k, args.inkrelay, args.cache, args.threshold_um)
        result.extend(a)
        sets.update(b)
        for r in a:
            print(json.dumps(r, allow_nan=False), flush=True)
    good = [r for r in result if r["scoreable"]]
    means = defaultdict(dict)
    for r in ("native", "relay"):
        for m in ("best", "zero"):
            means[r][m] = float(np.mean([x[r][m] for x in good])) if good else None
    wins = {
        r: sum(
            x[r]["best"] > x["native" if r == "relay" else "relay"]["best"]
            for x in good
        )
        for r in ("native", "relay")
    }
    summary = dict(
        official_pin=PIN,
        keys=list(args.keys),
        scoreable=len(good),
        total=len(result),
        means=dict(means),
        wins=wins,
        crosscheck="Official SurfaceMapper and native rasterizer, identity physical affine, no seam fill, integer label addresses actually used by each method",
        results=result,
    )
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "comparison.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    np.savez_compressed(args.out / "comparison-maps.npz", **sets)
    print({k: v for k, v in summary.items() if k != "results"}, flush=True)
