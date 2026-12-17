"""Inspect, verify or fetch only mesh, annotation and metadata inputs used here."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

KEYS = ("0009B_3", "0139_2", "0139_29", "0500P2_26", "0841_0", "1667_0")
EXPECTED = (92, 81737443)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inkrelay", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--fetch", action="store_true", help="Opt in to bounded anonymous S3 downloads")
    mode.add_argument("--verify", action="store_true", help="Read and verify existing input bytes only")
    a = p.parse_args()
    source = json.loads((a.inkrelay / "inputs.json").read_bytes())
    assert source["bucket"] == "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
    rows = [r for r in source["files"] if r["stage"] == "masks" and r["set"] in KEYS]
    if (len(rows), sum(r["bytes"] for r in rows)) != EXPECTED:
        raise ValueError("Missing or altered original snapshot inventory")
    assert len({r["path"] for r in rows}) == len(rows)
    print(f"{len(rows)} pinned objects, {EXPECTED[1]:,} bytes; no CT volume chunks")
    if a.fetch:
        sys.path.insert(0, str(a.inkrelay.resolve()))
        from pipeline import fetch
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda entry: fetch(entry, a.cache), rows))
        print("All fetched or pre-existing items match the source manifest")
    elif a.verify:
        for entry in rows:
            path = a.cache / entry["path"]
            with path.open("rb") as h:
                if (path.stat().st_size != entry["bytes"] or
                    hashlib.file_digest(h, "sha256").hexdigest() != entry["sha256"]):
                    raise OSError(f"Missing or changed official object: {entry['path']}")
        print("All cached inputs match the source manifest")

if __name__ == "__main__":
    main()
