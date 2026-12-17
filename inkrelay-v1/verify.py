"""Independently decode each output chunk; verify the manifest and data extents."""

import argparse
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify(root, with_zarr=False):
    root = Path(root)
    count = 0
    stack = []
    if with_zarr:
        import zarr
    for p in sorted(root.glob("*/relay.json")):
        d = json.loads(p.read_text())
        counts = []
        h, w = d["target_shape_yx"]
        for name in d["planes"]:
            folder = p.parent / (name + ".zarr") / "0"
            a = json.loads((folder / ".zarray").read_text())
            assert a["shape"] == [h, w] and a["dtype"] == "|u1"
            assert a["chunks"] == [512, 512] and a["fill_value"] == 0
            total = 0
            paths = sorted(folder.glob("[0-9]*/[0-9]*"))
            if with_zarr:
                arr = zarr.open_array(str(folder), mode="r")
            for t, file in enumerate(paths):
                j, i = int(file.parent.name), int(file.name)
                assert 512 * j < h and 512 * i < w
                buf = zlib.decompress(file.read_bytes())
                assert len(buf) == 512 * 512
                img = np.frombuffer(buf, np.uint8).reshape(512, 512)
                assert not np.any((img != 0) & (img != 255))
                assert not img[h - 512 * j :].any() and not img[:, w - 512 * i :].any()
                if with_zarr and t in (0, len(paths) // 2, len(paths) - 1):
                    y, x = j * 512, i * 512
                    assert np.array_equal(
                        img[: h - y, : w - x], arr[y : y + 512, x : x + 512]
                    )
                total += np.count_nonzero(img)
                count += 1
            counts.append(int(total))
        assert counts == d["target_nonzero_px"], (p, counts, d["target_nonzero_px"])
        stack.append([d["sample"], d["segment"], *counts])
    if not stack:
        raise ValueError("No mask sets found")
    return {
        "sets": len(stack),
        "stored_chunks": count,
        "positive_px": sum(row[2] for row in stack),
        "supervised_px": sum(row[3] for row in stack),
        "rows": stack,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?", default=Path("data"))
    parser.add_argument(
        "--with-zarr",
        action="store_true",
        help="Also open representative chunks with Zarr 3",
    )
    args = parser.parse_args()
    print(json.dumps(verify(args.data, args.with_zarr), indent=2))
