"""Read one full-resolution T2 input tile plus independently gated label planes.

Local reads only. No web requests. See README.md before designing a training split.
"""

import argparse
from pathlib import Path

import numpy as np
import zarr

from relay import read
from verify import sha

BASE = Path(__file__).resolve().parent


def read_patch(
    key, j, i, cache=BASE / "example", data=BASE / "data", *, allow_flagged=False
):
    """Return the requested 128x128 T2 depth stack and masks, cropped at canvas edges.

    A missing CT object is an error (unlike a deliberately sparse zero mask).
    Use loss_mask only after specifying experiment-level train/test boundaries.
    """
    d = read(BASE / "catalog.json")[key]
    flags = read(BASE / "evidence/source_flags.json")[key]
    if flags["suspected_mesh_disagreement"] and not allow_flagged:
        raise ValueError(f"Source flagged for possible mesh disagreement: {key}")
    root = Path(data) / key
    meta = read(root / "relay.json")
    if meta["target_render"] != d["new"] or meta["source_labels"] != d["origin"]:
        raise ValueError("Output provenance mismatch")
    obj = Path(cache) / d["new"] / "0"
    m = read(obj / ".zarray")
    z, h, w = m["shape"]
    if not (
        m["chunks"] == [z, 128, 128]
        and m["dtype"] == "|u1"
        and m["order"] == "C"
        and m["compressor"] is None
        and not m["filters"]
        and m["dimension_separator"] == "/"
        and [h, w] == meta["target_shape_yx"]
    ):
        raise ValueError("Unsupported CT layout or mismatched frame")
    y, x = j * 128, i * 128
    if not (0 <= y < h and 0 <= x < w):
        raise IndexError("Tile is outside the destination")
    path = obj / "0" / str(j) / str(i)
    hashes = {e["path"]: e["sha256"] for e in read(BASE / "inputs.json")["files"]}
    for f in (obj / ".zarray", path):
        name = f.relative_to(Path(cache)).as_posix()
        if not f.is_file():
            raise FileNotFoundError(f"Supply the actual T2 object: {name}")
        if name in hashes and sha(f) != hashes[name]:
            raise ValueError("Hash mismatch: " + name)
    sy, sx = min(128, h - y), min(128, w - x)
    ct = np.frombuffer(path.read_bytes(), dtype="u1").reshape(z, 128, 128)[:, :sy, :sx]

    def get_mask(name):
        arr = zarr.open_array(str(root / (name + ".zarr") / "0"), mode="r")
        if arr.shape != (h, w):
            raise ValueError("Unexpected mask shape")
        return arr[y : y + sy, x : x + sx] > 0

    ink = get_mask("inklabels")
    sup = get_mask("supervision")
    has_split = "validation" in meta["planes"]
    val = get_mask("validation") if has_split else np.zeros_like(sup)
    return dict(
        ct=ct,
        ink=ink,
        supervision=sup,
        validation=val,
        has_validation=has_split,
        source_flagged=bool(flags["suspected_mesh_disagreement"]),
        loss_mask=sup & ~val,
        tile_yx=np.array([j, i]),
        key=key,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--key", default="0139_2")
    p.add_argument("--tile", nargs=2, type=int, default=[7, 9], metavar=("Y", "X"))
    p.add_argument("--cache", type=Path, default=BASE / "example")
    p.add_argument("--data", type=Path, default=BASE / "data")
    p.add_argument("--out", type=Path, help="Optional output path (a new NPZ file)")
    a = p.parse_args()
    v = read_patch(a.key, *a.tile, cache=a.cache, data=a.data)
    takes = v["loss_mask"]
    print(
        a.key,
        "CT shape:",
        v["ct"].shape,
        "candidate pixels:",
        int(takes.sum()),
        "positive candidates:",
        int((takes & v["ink"]).sum()),
        "has validation:",
        v["has_validation"],
    )
    if a.out:
        with a.out.open("xb") as f:
            np.savez_compressed(f, **v)
