"""Independently decode every exported Zarr chunk and match dense C++ label hash."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import zarr


def verify_archive(exports, report, upstream_dense=None):
    rows = []
    for r in report["records"]:
        data = exports / r["key"] / r["key"]
        geo = json.loads((data / "relay.json").read_bytes())
        h,w = r["new_shape"]
        names = geo["planes"]
        assert names[:2] == ["inklabels", "supervision"]
        assert r["comparison_verified"]
        assert r["dense"]["independently_zero_skipped_tiles"] == r["total_tiles"] - r["retained_tiles"]
        arrays = [zarr.open_array(str(data / (name + ".zarr") / "0"), mode="r") for name in names]
        assert all(tuple(arr.shape) == (h,w) and arr.chunks == (512,512) and arr.fill_value == 0 for arr in arrays)
        dig = hashlib.sha256()
        flat_hash = hashlib.sha256()
        pops = np.zeros(len(arrays), np.int64)
        nonzero = 0
        tile_count = 0
        for y in range(0, h, 512):
            stripe = np.zeros((min(512,h-y),w),np.uint8)
            for x in range(0, w, 512):
                y1,x1 = min(y+512,h), min(x+512,w)
                code = np.zeros((y1-y,x1-x), np.uint8)
                for bit, ar in enumerate(arrays):
                    v = ar[y:y1,x:x1]
                    valid = v == 255
                    assert not np.any((v != 0) & ~valid)
                    pops[bit] += np.count_nonzero(valid)
                    code |= valid.astype(np.uint8) << bit
                tile_count += int(code.any())
                nonzero += np.count_nonzero(code)
                dig.update(code.tobytes())
                stripe[:,x:x1] = code
            flat_hash.update(stripe.tobytes())
        assert dig.hexdigest() == r["sparse"]["digest"] == r["dense"]["digest"]
        assert pops.tolist() == geo["target_nonzero_px"] == r["export"]["target_nonzero_px"]
        assert nonzero == r["dense"]["nonzero"]
        native_array_match = None
        if upstream_dense is not None and upstream_dense["key"] == r["key"]:
            assert flat_hash.hexdigest() == upstream_dense["official_full_labels_sha256"]
            native_array_match = True
        rows.append(dict(flat_yx_digest=flat_hash.hexdigest(), matches_direct_official_transfer_array=native_array_match, key=r["key"], shape=[h,w], planes=names, plane_nonzero=pops.tolist(), nonzero_any=int(nonzero), nonzero_tiles=tile_count, digest=dig.hexdigest()))
    return dict(zarr_implementation=zarr.__version__, label_sets=rows, dense_bit_exact=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exports", type=Path, required=True)
    p.add_argument("--sparse-report", type=Path, required=True)
    p.add_argument("--direct-official", type=Path, help="Optional independent full transfer_array hash")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    baseline=json.loads(a.direct_official.read_bytes()) if a.direct_official else None
    report = verify_archive(a.exports, json.loads(a.sparse_report.read_bytes()), baseline)
    s=json.dumps(report, indent=2)+"\n"
    if a.out is not None:
        with a.out.open("x") as f:f.write(s)
    print(s,end="")
