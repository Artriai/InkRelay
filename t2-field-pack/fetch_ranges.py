"""Fetch contiguous central-depth byte ranges of the preplanned public CT chunks."""

import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
HOST = urlsplit(BASE).hostname


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read_object(path, start, count, total, *, full=False):
    parts = path.split("/")
    if (
        "://" in path
        or not re.fullmatch(r"PHerc[A-Za-z0-9_+./-]+", path)
        or ".." in parts
        or "" in parts
    ):
        raise ValueError("Unexpected raw CT object key")
    url = BASE + quote(path, safe="/")
    end = start + count - 1
    headers = {
        "User-Agent": "InkRelay-local-T2-range-audit",
        "Accept-Encoding": "identity",
    }
    if not full:
        headers["Range"] = f"bytes={start}-{end}"
    expected = total if full else count
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers=headers), timeout=45) as r:
                if urlsplit(r.geturl()).hostname != HOST:
                    raise ValueError("Unexpected response host")
                if full:
                    if r.status != 200:
                        raise ValueError(f"Expected 200, got {r.status}")
                else:
                    cr = r.headers.get("Content-Range")
                    if r.status != 206 or cr != f"bytes {start}-{end}/{total}":
                        raise ValueError(
                            f"Unexpected range reply: status {r.status}, Content-Range {cr!r}"
                        )
                if int(r.headers.get("Content-Length", "-1")) != expected:
                    raise ValueError("Unexpected Content-Length")
                data = r.read(expected + 1)
                if len(data) != expected:
                    raise ValueError("Wrong number of raw bytes")
                return dict(
                    body=data,
                    etag=r.headers.get("ETag"),
                    date=r.headers.get("Last-Modified"),
                    content_range=r.headers.get("Content-Range"),
                )
        except OSError:
            if attempt == 2:
                raise
            time.sleep(0.4 * (attempt + 1))
    raise AssertionError("unreachable")


def fetch(plan, root):
    (z, h, w) = plan["patch_shape_zyx"]
    count = plan["bytes_per_crop"]
    assert (
        z * h * w == count
        and count <= 1_000_000
        and len(plan["records"]) * count <= 15_000_000
    )
    root.mkdir(parents=True, exist_ok=False)

    def once(row):
        i = row["id"]
        if not re.fullmatch(r"[a-z0-9_]+", i):
            raise ValueError("Unexpected patch name")
        path = row["source_ct_object"]
        z0 = row["source_origin_zyx"][0]
        off = z0 * h * w
        r = read_object(path, off, count, row["ct_total_bytes"])
        b = r.pop("body")
        (root / (i + ".raw")).write_bytes(b)
        return dict(
            id=i,
            source_ct_object=path,
            range_offset=off,
            range_bytes=len(b),
            range_sha256=sha(b),
            **r,
        )

    seen = set()
    for row in plan["records"]:
        assert row["id"] not in seen
        seen.add(row["id"])
    with ThreadPoolExecutor(max_workers=6) as ex:
        records = list(ex.map(once, plan["records"]))
    # Verify one complete object yields exactly the same bytes at that range.
    # This is not a whole CT series; it is a single bounded 1.79 MB chunk.
    k = plan["records"][0]
    sel = records[0]
    r = read_object(
        k["source_ct_object"], 0, k["ct_total_bytes"], k["ct_total_bytes"], full=True
    )
    offset = sel["range_offset"]
    b = r.pop("body")
    if (
        r["etag"] != sel["etag"]
        or sha(b[offset : offset + count]) != sel["range_sha256"]
    ):
        raise ValueError("Range control does not match the source object")
    manifest = dict(
        source_bucket=BASE,
        range_download_bytes=len(records) * count,
        control_full_chunk_bytes=len(b),
        total_download_bytes=len(records) * count + len(b),
        control_full_chunk=dict(id=sel["id"], sha256=sha(b), etag=r["etag"]),
        records=records,
    )
    with (root / "ct-ranges.json").open("x") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(
        "Actual byte counts",
        {
            k: manifest[k]
            for k in (
                "range_download_bytes",
                "control_full_chunk_bytes",
                "total_download_bytes",
            )
        },
    )
    print("Range control exactly matches full chunk:", sel["id"], sha(b))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Opt into tightly bounded anonymous official S3 reads",
    )
    a = p.parse_args()
    if not a.fetch:
        p.error("Explicit --fetch is required to perform network reads.")
    fetch(json.loads(a.plan.read_bytes()), a.out)
