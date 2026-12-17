"""Recompute both CT comparison scores from stored maps; no C++ build needed."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from official_transfer_comparison import evaluate, read


def verify(inkrelay, comparison):
    result = read(comparison / "comparison.json")
    sources = {}
    for line in (inkrelay / "SHA256SUMS.txt").read_text().splitlines():
        h, p = line.split("  ", 1)
        sources[p] = h
    with np.load(comparison / "comparison-maps.npz", allow_pickle=False) as maps:
        for record in result["results"]:
            k, i = record["key"], record["index"]
            name = f"evidence/windows/{k}-{i}.npz"
            p = inkrelay / name
            if hashlib.sha256(p.read_bytes()).hexdigest() != sources[name]:
                raise ValueError("Archived CT window changed")
            pos = [maps[f"{k}_{i}_{x}_uv"] for x in ("native", "relay")]
            valid = maps[f"{k}_{i}_native_ok"] & maps[f"{k}_{i}_relay_ok"]
            with np.load(p, allow_pickle=False) as data:
                new = evaluate(dict(data), pos, valid)
            for x in ("common_xy", "xy_total", "scoreable"):
                if new[x] != record[x]:
                    raise ValueError(f"Support differs: {k}#{i}")
            if record["scoreable"]:
                for method in ("native", "relay"):
                    for test in ("best", "zero"):
                        if not math.isclose(
                            record[method][test],
                            new[method][test],
                            abs_tol=1e-9,
                            rel_tol=0,
                        ):
                            raise ValueError(f"Score differs: {method} {k}#{i} {test}")
                    if record[method]["lag"] != new[method]["lag"]:
                        raise ValueError("Depth-lag optimum changed")
    return dict(
        verified_windows=len(result["results"]),
        scoreable=result["scoreable"],
        means=result["means"],
        wins=result["wins"],
        method="Independent offline intensity-score replay from actual verified source CT and recorded geometric mappings.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inkrelay", type=Path, required=True)
    p.add_argument("--comparison", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(verify(a.inkrelay, a.comparison), indent=2))
