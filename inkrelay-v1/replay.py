"""Regenerate the CT comparison tables from the small archived data or from the public S3 inputs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ctcheck import evaluate, fixture
from relay import charts, read, write


def report(rows):
    okay = [r for r in rows if r["result"] == "ok"]
    if not okay:
        raise ValueError("No scorable windows")
    result = {
        "n": len(okay),
        "planned": len(rows),
        "means": {},
        "wins": {},
        "losses": {},
        "by_sample": {},
    }
    for m in ["resize", "affine", "relay", "resize_zero", "affine_zero", "relay_zero"]:
        result["means"][m] = float(np.mean([r[m] for r in okay]))
    for m in ["resize", "affine"]:
        result["wins"][m] = sum(r["relay"] > r[m] for r in okay)
        result["losses"][m] = sum(r["relay"] < r[m] for r in okay)
    by = defaultdict(list)
    for r in okay:
        by[r["key"].split("_")[0]].append(r)
    for k, v in sorted(by.items()):
        result["by_sample"][k] = {
            "n": len(v),
            **{
                m: float(np.mean([x[m] for x in v]))
                for m in ("resize", "affine", "relay")
            },
        }
    return result


def run(root=None, evidence="evidence", freeze=False):
    base = Path(__file__).resolve().parent
    plan = read(base / "ctplan.json")
    catalog = read(base / "catalog.json")
    rows = []
    folder = Path(evidence) / "windows"
    if freeze:
        if root is None:
            raise ValueError("Freeze needs full inputs")
        folder.mkdir(parents=True, exist_ok=False)
    for key, centers in plan.items():
        d = catalog[key]
        if root is not None:
            tr = charts(d, root)
        for idx, center in enumerate(centers):
            f = folder / (key + "-" + str(idx) + ".npz")
            if root is None:
                with np.load(f, allow_pickle=False) as obj:
                    inputs = dict(obj)
            else:
                inputs = fixture(d, tr, center, root)
            if freeze:
                np.savez_compressed(f, **inputs)
            row = evaluate(**inputs)
            rows.append({"key": key, "index": idx, "center": center, **row})
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cache",
        help="Verified public inputs for recomputing maps and crops instead of replaying stored local windows",
    )
    p.add_argument("--evidence", default="evidence")
    p.add_argument(
        "--freeze",
        action="store_true",
        help="Write new fixture files; requires an empty output and a cache",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="Compare all results to the distributed scores",
    )
    a = p.parse_args()
    rows = run(a.cache, a.evidence, a.freeze)
    summary = report(rows)
    if a.freeze:
        write(Path(a.evidence) / "ct.json", rows)
        write(Path(a.evidence) / "summary.json", summary)
    if a.check:
        ref = read(Path(a.evidence) / "ct.json")
        if len(ref) != len(rows):
            raise RuntimeError("Row count mismatch")
        for expected, actual in zip(ref, rows):
            for key, val in expected.items():
                if isinstance(val, float):
                    if not np.isclose(actual[key], val, rtol=0, atol=1e-5):
                        raise RuntimeError((expected, actual))
                elif val != actual[key]:
                    raise RuntimeError((expected, actual))
        print("Matched all archived windows.")
    print(json.dumps(summary, indent=2))
