"""Run the capsule locally, or opt in to downloading hash-pinned public inputs."""

import argparse
import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

from relay import read, run, write
from verify import sha

BASE = Path(__file__).resolve().parent
ORIGIN = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"


def fetch(item, root):
    key = item["path"]
    if not key.startswith("PHerc") or ".." in key.split("/") or "\\" in key:
        raise ValueError("Unexpected object key")
    dest = root / key
    if dest.exists():
        if sha(dest) != item["sha256"]:
            raise OSError(f"Cached object changed: {key}")
        return
    tmp = dest.with_name(dest.name + ".partial")
    dest.parent.mkdir(parents=True, exist_ok=True)
    for trial in range(3):
        try:
            with urlopen(ORIGIN + quote(key, safe="/+._-"), timeout=80) as resp:
                raw = resp.read(item["bytes"] + 1)
            break
        except OSError:
            if trial == 2:
                raise
            time.sleep(1 + trial)
    if len(raw) != item["bytes"] or hashlib.sha256(raw).hexdigest() != item["sha256"]:
        raise OSError(f"Upstream bytes changed: {key}")
    tmp.write_bytes(raw)
    os.replace(tmp, dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--sets", nargs="+", default=["0139_2"], help="Names from catalog.json, or all"
    )
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("rebuilt"))
    p.add_argument(
        "--example",
        action="store_true",
        help="Read only the bundled complete 0139_2 example",
    )
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Opt in to anonymous public S3 GETs with checksum verification",
    )
    p.add_argument(
        "--checks",
        action="store_true",
        help="Also fetch/read original CT windows and available model previews",
    )
    p.add_argument(
        "--inspect",
        action="store_true",
        help="Print the source size without making a request",
    )
    args = p.parse_args()
    g = read(BASE / "catalog.json")
    keys = list(g) if args.sets == ["all"] else list(dict.fromkeys(args.sets))
    if not set(keys) <= set(g):
        p.error("Unknown set; see catalog.json")
    if args.example and (keys != ["0139_2"] or args.fetch or args.checks):
        p.error(
            "--example uses only the bundled 0139_2 set and cannot be combined with network or --checks"
        )
    needed = read(BASE / "inputs.json")["files"]
    items = [
        x for x in needed if x["set"] in keys and (args.checks or x["stage"] == "masks")
    ]
    print(f"{len(items)} source objects; {sum(x['bytes'] for x in items) / 1e6:.2f} MB")
    if args.inspect:
        return
    root = BASE / "example" if args.example else args.cache
    if args.fetch:
        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(lambda x: fetch(x, root), items))
    else:
        for item in items:
            f = root / item["path"]
            if not f.is_file() or sha(f) != item["sha256"]:
                raise OSError(
                    f"Missing or changed input: {f}; use --example or explicitly --fetch"
                )
    results = []
    for key in keys:
        print("Transferring", key, flush=True)
        d = g[key]
        meta = run(d, root, args.out / key)
        print("Counts:", meta["target_nonzero_px"], flush=True)
        if args.checks and "ink_t2" in d:
            from inkcheck import proxy

            results.append(proxy(key, d, root, args.out))
    if args.checks:
        from ctcheck import run_ct
        from replay import report

        plan = read(BASE / "ctplan.json")
        rows = run_ct({k: g[k] for k in keys}, plan, root)
        write(args.out / "ct.json", rows)
        write(args.out / "summary.json", report(rows))
        if results:
            write(args.out / "prediction.json", results)


if __name__ == "__main__":
    main()
