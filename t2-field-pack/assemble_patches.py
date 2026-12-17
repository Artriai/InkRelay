"""Pair bounded T2 CT ranges with the original InkRelay label crops."""

import argparse
import json
from pathlib import Path

import numpy as np

from plan_patches import crop_tiles, digest


def assemble(bundle, plan_file, raw, out):
    plan = json.loads(plan_file.read_bytes())
    fetched = json.loads((raw / "ct-ranges.json").read_bytes())
    d = {p["id"]: p for p in fetched["records"]}
    arrays = {}
    obj_ids = set()
    totals = {}
    for p in plan["records"]:
        name = p["id"]
        if name in obj_ids:
            raise ValueError("Duplicate patch")
        obj_ids.add(name)
        z, y, x = p["source_origin_zyx"]
        k = p["key"]
        h, w = plan["patch_shape_zyx"][1:]
        r = d[name]
        if r["source_ct_object"] != p["source_ct_object"]:
            raise ValueError("Source object mismatch")
        if r["range_offset"] != z * h * w or r["range_bytes"] != plan["bytes_per_crop"]:
            raise ValueError("Wrong byte range")
        pack = (raw / (name + ".raw")).read_bytes()
        if digest(pack) != r["range_sha256"]:
            raise ValueError("CT range changed")
        ct = np.frombuffer(pack, np.uint8).reshape(plan["patch_shape_zyx"])
        if ct.std() <= 3 or np.count_nonzero(ct) < 0.95 * ct.size:
            raise ValueError(f"Empty or masked CT {name}")
        tiles, src = crop_tiles(bundle, k, y // 512, x // 512)
        if src != p["mask_tiles"]:
            raise ValueError("Original archived masks changed")
        xy = (slice(y % 512, y % 512 + h), slice(x % 512, x % 512 + w))
        labels = {tag: a[xy].copy() for tag, a in tiles.items()}
        for tag, a in labels.items():
            if digest(a.tobytes()) != p["mask_sha256"][tag]:
                raise ValueError("Wrong label crop")
        a, v, s = (labels[k] > 0 for k in ("inklabels", "validation", "supervision"))
        use = s & ~v if p["side"] == "train" else s & v
        if p["side"] == "train" and np.any(v):
            raise ValueError(
                "Inherited validation would leak through a training image footprint"
            )
        pos = int((a & use).sum())
        neg = int((~a & use).sum())
        if [pos, neg] != [p["active_positive"], p["active_negative"]]:
            raise ValueError("Label count mismatch")
        arrays[name + "_ct"] = ct
        arrays.update({f"{name}_{tag}": data for tag, data in labels.items()})
        p.update(
            ct_sha256=r["range_sha256"],
            preview_unmasked_fraction=float(np.mean(ct > 0)),
            ct_lateral_std=float(ct.std()),
            active_ignored=h * w - pos - neg,
        )
        q = totals.setdefault(
            p["side"],
            dict(
                patches=0,
                positive=0,
                negative=0,
                ignored=0,
                inherited_validation_outside_source_supervision=0,
            ),
        )
        q["patches"] += 1
        q["positive"] += pos
        q["negative"] += neg
        q["ignored"] += h * w - pos - neg
        q["inherited_validation_outside_source_supervision"] += int((v & ~s).sum())
    if len({x["ct_sha256"] for x in plan["records"]}) != len(plan["records"]):
        raise ValueError("Duplicated CT bytes in the sample set")
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    p = out / "data.npz"
    np.savez_compressed(p, **arrays)
    plan.update(
        total_training_records=totals["train"]["patches"],
        total_validation_records=totals["validation"]["patches"],
        ct_fetched=fetched,
        totals=totals,
        fixture_bytes=p.stat().st_size,
        fixture_sha256=digest(p.read_bytes()),
    )
    (out / "manifest.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps(totals, indent=2))
    print("Fixture", p.stat().st_size, digest(p.read_bytes()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inkrelay", type=Path, required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--raw-ranges", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    assemble(a.inkrelay, a.plan, a.raw_ranges, a.out)
