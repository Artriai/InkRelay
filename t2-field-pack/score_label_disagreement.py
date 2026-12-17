"""Measure how much the label targets disagree on an identical real CT footprint.

These are descriptive disagreements, not ground-truth error rates.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_bytes())


def verify_npz(name, expected):
    p = ROOT / name
    if hashlib.sha256(p.read_bytes()).hexdigest() != expected:
        raise ValueError("Hash mismatch: " + name)
    return np.load(p, allow_pickle=False)


def count(hits):
    return int(np.count_nonzero(hits))


def inspect(data, base, m):
    fields = (
        "patches",
        "inkrelay_active",
        "triple_common_support",
        "affine_pair_support",
        "resize_pair_support",
        "affine_pair_disagree",
        "resize_pair_disagree",
        "affine_triple_disagree",
        "resize_triple_disagree",
        "validation_outside_supervision_ink",
        "validation_outside_supervision_nonink",
    )
    side = {k: dict.fromkeys(fields, 0) for k in ("train", "validation")}
    details = []
    for r in m["records"]:
        id = r["id"]
        ink, sup, held = (
            data[f"{id}_{k}"] > 0 for k in ("inklabels", "supervision", "validation")
        )
        train = r["side"] == "train"
        active = sup & ~held if train else sup & held
        defs = {}
        for k in ("affine", "resize"):
            q = base[f"{id}_{k}"]
            b, s, v = ((q & n) > 0 for n in (1, 2, 4))
            active_alt = s & ~v if train else s & v
            defs[k] = (b, active & active_alt)
        commons = defs["affine"][1] & defs["resize"][1]
        d = {
            "patches": 1,
            "inkrelay_active": count(active),
            "triple_common_support": count(commons),
            "affine_pair_support": count(defs["affine"][1]),
            "resize_pair_support": count(defs["resize"][1]),
            "affine_pair_disagree": count(
                (ink ^ defs["affine"][0]) & defs["affine"][1]
            ),
            "resize_pair_disagree": count(
                (ink ^ defs["resize"][0]) & defs["resize"][1]
            ),
            "affine_triple_disagree": count((ink ^ defs["affine"][0]) & commons),
            "resize_triple_disagree": count((ink ^ defs["resize"][0]) & commons),
            "validation_outside_supervision_ink": count(held & ~sup & ink),
            "validation_outside_supervision_nonink": count(held & ~sup & ~ink),
        }
        assert len(fields) == len(d)
        for field, v in d.items():
            side[r["side"]][field] += v
        details.append({"id": id, "sample": r["sample"], "side": r["side"], **d})
    for r in side.values():
        for mm in ("affine", "resize"):
            for support in ("pair", "triple"):
                divisor = (
                    r["triple_common_support"]
                    if support == "triple"
                    else r[mm + "_pair_support"]
                )
                c = mm + "_" + support + "_disagree"
                r[c + "_fraction"] = r[c] / divisor if divisor else None
    return dict(
        totals=side,
        patches=details,
        inference="Label disagreement on common known masks, not ink error.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    m = read(ROOT / "manifest.json")
    b = read(ROOT / "alternatives.json")
    with (
        verify_npz("data.npz", m["fixture_sha256"]) as data,
        verify_npz("alternatives.npz", b["sha256"]) as alt,
    ):
        out = inspect(data, alt, m)
    doc = json.dumps(out, indent=2) + "\n"
    if a.out:
        with a.out.open("x") as f:
            f.write(doc)
    print(json.dumps(out["totals"], indent=2))
