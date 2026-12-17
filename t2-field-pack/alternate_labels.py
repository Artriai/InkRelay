"""Supply two source-mask baselines for the same real T2 CT crops.

Requires the original InkRelay tar/zip extracted, plus its already-hash-pinned
public input cache. No network, redraw, preview models, or model training.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def read(p):
    return json.loads(p.read_bytes())


def sample(mask, q):
    q = np.floor(q + 0.5).astype("i8")
    good = (
        (q[:, 0] >= 0)
        & (q[:, 1] >= 0)
        & (q[:, 0] < mask.shape[0])
        & (q[:, 1] < mask.shape[1])
    )
    out = np.zeros(len(q), np.uint8)
    if not good.any():
        return out
    ids = np.flatnonzero(good)
    seen = q[good] // 512
    for i, j in np.unique(seen, axis=0):
        use = np.all(seen == [i, j], axis=1)
        ix = ids[use]
        xy = (q[ix] % 512).T
        out[ix] = mask.tile(int(i), int(j))[tuple(xy)]
    return out


def build(bundle, cache, plan, output):
    sys.path.insert(0, str(bundle.resolve()))
    from relay import Masks

    catalog = read(bundle / "catalog.json")
    pin = {x["path"]: x for x in read(bundle / "inputs.json")["files"]}
    by_key = {}
    arrays = {}
    for r in plan["records"]:
        k = r["key"]
        if k not in by_key:
            d = catalog[k]
            # Just the actual official source masks, verified against InkRelay's frozen manifest.
            source = []
            for name in d["array_names"]:
                p = d["origin"] + name + ".zarr/0/"
                for leaf in ("zarr.json", "c/0/0"):
                    key = p + leaf
                    v = pin[key]
                    actual = cache / key
                    with actual.open("rb") as fp:
                        h = hashlib.file_digest(fp, "sha256").hexdigest()
                    if h != v["sha256"] or actual.stat().st_size != v["bytes"]:
                        raise ValueError("Source label input changed")
                    source.append({"path": key, "sha256": h, "bytes": v["bytes"]})
            mask = Masks(d, cache)
            meta = read(bundle / "data" / k / "relay.json")
            assert (
                meta["target_render"] == d["new"]
                and meta["source_labels"] == d["origin"]
            )
            assert meta["planes"][:2] == ["inklabels", "supervision"]
            global_affine = np.asarray(meta["target_to_source_affine_yx"])
            by_key[k] = (mask, meta, global_affine, source)
        m, o, A, _ = by_key[k]
        _, y, x = r["source_origin_zyx"]
        _, h, w = plan["patch_shape_zyx"]
        pts = np.moveaxis(np.mgrid[y : y + h, x : x + w], 0, -1).reshape((-1, 2))
        uv_resize = (pts + 0.5) * np.asarray(o["source_shape_yx"]) / np.asarray(
            o["target_shape_yx"]
        ) - 0.5
        uv_affine = pts @ A[:2] + A[2]
        for which, uv in [("resize", uv_resize), ("affine", uv_affine)]:
            # Packed 1=ink, 2=supervision, 4=inherited validation.
            code = sample(m, uv).reshape(h, w)
            if (code > 7).any():
                raise ValueError("Invalid bitmask")
            arrays[r["id"] + "_" + which] = code
    if output.exists():
        raise FileExistsError(output)
    np.savez_compressed(output, **arrays)
    res = dict(
        sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        bytes=output.stat().st_size,
        expected_sets=sorted(by_key),
        source_label_objects={k: v[3] for k, v in by_key.items()},
        methods={
            "resize": "(target_index+0.5)*source_size/target_size-0.5, nearest",
            "affine": "InkRelay frozen robust global affine seed, nearest",
        },
        packed_masks={"ink": 1, "supervision": 2, "inherited_validation": 4},
    )
    output.with_suffix(".json").write_text(json.dumps(res, indent=2) + "\n")
    print(len(arrays), "alternative masks; SHA256", res["sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inkrelay", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    build(a.inkrelay, a.cache, read(a.manifest), a.out)
