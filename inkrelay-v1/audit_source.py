"""Regenerate the chosen window centers from local masks or audit a public snapshot."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from relay import Masks, read


def choose(d, cache):
    masks = Masks(d, cache)
    shards = masks.arrays[0]
    coords = []
    for ij in sorted(shards.present):
        tile = shards.tile(ij)
        pts = np.argwhere(tile[::4, ::4] > 0)
        if len(pts) < 16:
            continue
        med = pts.mean(0)
        v = pts[np.argmin(np.sum((pts - med) ** 2, axis=1))]
        coords.append(v * 4 + np.array(ij) * 512)
    if not coords:
        raise ValueError("No positive support in source")
    which = np.rint(np.linspace(0, len(coords) - 1, min(6, len(coords)))).astype(int)
    dst = np.asarray(read(Path(cache) / d["new"] / "0/.zarray")["shape"][1:])
    sampling = 1 if d["um"] > 5 else 4
    return (
        np.rint((np.asarray(coords)[which] + 0.5) * dst / masks.shape / sampling - 0.5)
        .astype(int)
        .tolist()
    )


def audit(g, p):
    data = Path(p).read_bytes()
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    s = json.loads(data)["samples"]
    found = set()
    for name, sample in s.items():
        for b in (sample.get("segments") or {}).values():
            superseded = {
                o["origins"][0]["path"]: o["properties"]["superseded_by"]
                for o in b["data"]
                if o["type"] == "layers-zarr"
                and (o.get("properties") or {}).get("superseded_by")
            }
            for o in b["data"]:
                if o["type"] != "ink-labels":
                    continue
                label_source = (
                    (o.get("creation_info") or {}).get("target", {}).get("render", "")
                )
                old = label_source.removeprefix("s3://vesuvius-challenge-open-data/")
                if old in superseded:
                    found.add(
                        (
                            name,
                            b["id"],
                            old,
                            superseded[old]["path"],
                            o["origins"][0]["path"],
                        )
                    )
    expected = {
        (d["sample"], d["segment"], d["old"], d["new"], d["origin"]) for d in g.values()
    }
    return {
        "match": len(found & expected),
        "absent": sorted(expected - found),
        "additional": sorted(found - expected),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path)
    p.add_argument(
        "--metadata", type=Path, help="A public metadata.json snapshot (JSON or gzip)"
    )
    args = p.parse_args()
    base = Path(__file__).resolve().parent
    if args.cache is None and args.metadata is None:
        p.error("Choose --cache or --metadata")
    g = read(base / "catalog.json")
    if args.metadata:
        print(json.dumps(audit(g, args.metadata), indent=2))
    if args.cache:
        plan = read(base / "ctplan.json")
        for k, d in g.items():
            if choose(d, args.cache) != plan[k]:
                raise RuntimeError("Center mismatch: " + k)
        print("Verified all 96 center selections.")
