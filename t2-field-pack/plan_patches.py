"""Find a deterministic set of small T2 patches with a specimen-held-out split."""

import argparse
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np

B = 128
Z = 17
SCHEDULE = {
    "0009B_3": ("train", 4),
    "1667_0": ("train", 4),
    "1667_3": ("train", 4),
    "1667_7": ("train", 4),
    "1667_15": ("train", 4),
    "1667_19": ("train", 4),
    "0841_0": ("validation", 5),
    "0841_1": ("validation", 5),
    "0841_2": ("validation", 5),
}
# Exclude the original three diagnostic patches everywhere: this is new patch evidence.
SMOKE_TEST_TILES = {(175, 82), (175, 79), (176, 81)}


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(b):
    return hashlib.sha256(b).hexdigest()


def crop_tiles(bundle, key, j, i):
    """Decode just one sparse InkRelay physical 512² label tile in each plane."""
    tiles = {}
    sources = {}
    for k in ("inklabels", "supervision", "validation"):
        rel = Path("data") / key / (k + ".zarr") / "0" / str(j) / str(i)
        p = bundle / rel
        b = p.read_bytes() if p.is_file() else None
        sources[k] = dict(
            path=rel.as_posix(),
            present=b is not None,
            sha256=digest(b) if b is not None else None,
        )
        if b is None:
            tiles[k] = np.zeros((512, 512), np.uint8)
        else:
            u = np.frombuffer(zlib.decompress(b), np.uint8).reshape(512, 512)
            if np.any((u != 0) & (u != 255)):
                raise ValueError("Expect binary masks: " + str(rel))
            tiles[k] = u
    return tiles, sources


def enumerate_tiles(bundle, key, source, shape, side):
    patches = []
    pages = list(
        (bundle / "data" / key / "supervision.zarr" / "0").glob("[0-9]*/[0-9]*")
    )
    for p in sorted(pages, key=lambda p: (int(p.parent.name), int(p.name))):
        j, i = int(p.parent.name), int(p.name)
        tiles, src = crop_tiles(bundle, key, j, i)
        for row in range(4):
            for col in range(4):
                jj, ii = j * 4 + row, i * 4 + col
                if key == "0009B_3" and (jj, ii) in SMOKE_TEST_TILES:
                    continue
                y, x = jj * B, ii * B
                if y + B > shape[1] or x + B > shape[2]:
                    continue
                cut = (slice(row * B, (row + 1) * B), slice(col * B, (col + 1) * B))
                a, s, v = (tiles[k][cut] > 0 for k in tiles)
                if side == "train":
                    # The whole training image crop avoids inherited validation, not just loss.
                    if v.any():
                        continue
                    use = s
                else:
                    # Never call an inherited validation pixel trusted if it is outside
                    # the explicitly reviewed source supervision.
                    use = s & v
                pos = int((a & use).sum())
                neg = int((~a & use).sum())
                if pos < 256 or neg < 512 or pos + neg < 4096:
                    continue
                frac = pos / (pos + neg)
                if not (0.04 <= frac <= 0.80):
                    continue
                patches.append(
                    dict(
                        key=key,
                        side=side,
                        sample=source["sample"],
                        segment=source["segment"],
                        volume=source["target_volume"],
                        pitch=source["um"],
                        tile_yx=[jj, ii],
                        source_origin_zyx=[shape[0] // 2 - Z // 2, y, x],
                        source_ct_object=source["new"]
                        + "0/0/"
                        + str(jj)
                        + "/"
                        + str(ii),
                        ct_total_bytes=shape[0] * B * B,
                        active_positive=pos,
                        active_negative=neg,
                        original_supervision=int(s.sum()),
                        original_inherited_validation=int(v.sum()),
                        validation_without_supervision=int((v & ~s).sum()),
                        unknown=int((~(s | v)).sum()),
                        mask_sha256={k: digest(tiles[k][cut].tobytes()) for k in tiles},
                        mask_tiles=src,
                    )
                )
    return patches


def choose(candidates, quota):
    if len(candidates) < quota:
        raise ValueError(f"Need {quota} distinct candidates, found {len(candidates)}")
    all_rows = sorted(candidates, key=lambda s: (s["tile_yx"][0], s["tile_yx"][1]))
    # All choices determined by tile presence, labels and distances; no CT score is used.
    first = all_rows[len(all_rows) // 2]
    picked = [first]
    left = [r for r in all_rows if r is not first]

    def dd(r, t):
        return sum((a - b) ** 2 for a, b in zip(r["tile_yx"], t["tile_yx"]))

    for _ in range(quota - 1):
        r = max(
            left,
            key=lambda q: (
                min(dd(q, t) for t in picked),
                -q["tile_yx"][0],
                -q["tile_yx"][1],
            ),
        )
        picked.append(r)
        left.remove(r)
    return picked


def plan(bundle, cache):
    catalog = read(bundle / "catalog.json")
    flags = read(bundle / "evidence/source_flags.json")
    inputs = read(bundle / "inputs.json")
    sha = {x["path"]: x["sha256"] for x in inputs["files"]}
    output = []
    sets = {}
    for k, (side, quota) in SCHEDULE.items():
        d = catalog[k]
        o = flags[k]
        if o["suspected_mesh_disagreement"] is not False:
            raise ValueError(f"Source flagged or unverified: {k}")
        key = d["new"] + "0/.zarray"
        blob = (cache / key).read_bytes()
        if digest(blob) != sha[key]:
            raise ValueError("T2 array metadata changed")
        meta = json.loads(blob)
        z, h, w = meta["shape"]
        if not (
            z >= Z
            and meta["chunks"] == [z, B, B]
            and meta["dtype"] == "|u1"
            and meta["compressor"] is None
            and not meta["filters"]
            and meta["order"] == "C"
            and meta["dimension_separator"] == "/"
            and meta["zarr_format"] == 2
        ):
            raise ValueError("Unsupported raw CT layout for byte-range access")
        release = read(bundle / "data" / k / "relay.json")
        if (
            release["target_shape_yx"] != [h, w]
            or release["target_render"] != d["new"]
            or release["source_labels"] != d["origin"]
        ):
            raise ValueError("Wrong geometry/provenance")
        candidates = enumerate_tiles(bundle, k, d, meta["shape"], side)
        via = choose(candidates, quota)
        for j, q in enumerate(via):
            q.update(
                id=f"{k.lower()}_t2_{j:02d}",
                physical_scan=o["scan_id"],
                zarr_metadata_key=key,
                zarr_metadata_sha256=sha[key],
                chart_shape_zyx=meta["shape"],
                source_label_prefix=d["origin"],
            )
        sets[k] = {
            "candidate_tiles": len(candidates),
            "selected_tiles": len(via),
            "side": side,
        }
        print(
            k, len(candidates), "candidates,", len(via), "selected,", side, flush=True
        )
        output.extend(via)
    species = {
        side: sorted({q["sample"] for q in output if q["side"] == side})
        for side in ("train", "validation")
    }
    if set(species["train"]) & set(species["validation"]):
        raise ValueError("Physical object appears on both sides")
    if len(set(rec["source_ct_object"] for rec in output)) != len(output):
        raise ValueError("Duplicate raw CT source")
    return dict(
        schema="inkrelay-t2-split-plan-v1",
        inkrelay_archive_sha256="ec1670e19aadf0dcf6e8536fb5abf5d2498968d7b2262471131f6d309fa50ed9",
        source_license="CC BY-NC 4.0",
        bytes_per_crop=B * B * Z,
        patch_shape_zyx=[Z, B, B],
        samples=species,
        sets=sets,
        criteria={
            "minimum_positive": 256,
            "minimum_negative": 512,
            "minimum_supervised": 4096,
            "positive_fraction": [0.04, 0.80],
            "train_touches_source_validation": False,
            "validation_support": "supervision AND inherited validation",
            "selection": "row-major median, then farthest-point selection on the native tile grid",
        },
        records=output,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inkrelay", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = plan(a.inkrelay, a.cache)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(
        len(result["records"]),
        "total CT ranges; expected bytes",
        len(result["records"]) * result["bytes_per_crop"],
    )
