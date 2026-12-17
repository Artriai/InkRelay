"""One-pass adaptive migration into a new sparse Zarr label directory (CPU)."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import mkdtemp
import time

import numpy as np

from official_transfer_comparison import PIN, build, mount, read, surfaces
from sparse_official import plan_tiles, target_boxes
from sparse_export import write_native_masks


def select(active, all_tiles, shape, strategy, cap):
    n=sum((y1-y0)*(x1-x0) for y0,y1,x0,x1 in active)
    ratio=n/int(np.prod(shape))
    if not 0 < cap <= 1 or not 0 <= ratio <= 1:
        raise ValueError("Invalid density threshold or tile coverage")
    choice=("sparse" if ratio <= cap else "dense") if strategy=="auto" else strategy
    if choice not in ("dense","sparse"):
        raise ValueError("Unsupported strategy")
    return choice,ratio,active if choice=="sparse" else all_tiles


def run(a):
    from relay import Masks
    info=read(a.inkrelay/"catalog.json")[a.key]
    flags=read(a.inkrelay/"evidence/source_flags.json")[a.key]
    if flags["suspected_mesh_disagreement"] is True:
        raise ValueError("Source is marked as a suspected mesh mismatch")
    if any(info["target_volume"] not in info[f] for f in ("src_mesh","dst_mesh","old","new")):
        raise ValueError("Old and replacement chart/render do not belong to one target volume")
    items=[r for r in read(a.inkrelay/"inputs.json")["files"] if r["set"]==a.key and r["stage"]=="masks"]
    if not items:
        raise ValueError("Missing input hashes for the given T2 pair")
    for entry in items:
        path=a.cache/entry["path"]
        with path.open("rb") as asset:
            if (path.stat().st_size != entry["bytes"] or
                hashlib.file_digest(asset,"sha256").hexdigest() != entry["sha256"]):
                raise OSError(f"Public source object changed: {entry['path']}")
    ih={r["path"]:r["sha256"] for r in items}
    a.output.mkdir(parents=True,exist_ok=True)
    dest=a.output/a.key
    if dest.exists():
        raise FileExistsError(dest)
    t=time.perf_counter()
    native,old_shape,shape,threshold=build(info,a.cache,surfaces(info,a.cache,ih))
    masks=Masks(info,a.cache)
    assert tuple(masks.shape)==tuple(old_shape)
    all_tiles=target_boxes(shape)
    active=plan_tiles(native,masks.keys,old_shape,shape)
    choice,density,selected=select(active,all_tiles,shape,a.strategy,a.max_active)
    atlas=None
    reported_lookup="chunk-cache"
    if a.atlas_cap_mib < 0:
        raise ValueError("Atlas memory cap cannot be negative")
    if a.atlas_cap_mib:
        from atlas_gather import Atlas
        try:
            atlas=Atlas(masks,limit_mib=a.atlas_cap_mib)
            reported_lookup="bound-atlas"
        except MemoryError:
            reported_lookup="chunk-cache-atlas-cap-fallback"
    temp=Path(mkdtemp(prefix=".inkrelay-",dir=a.output))
    try:
        meta=write_native_masks(temp/a.key,a.key,info,shape,native,masks,selected,threshold,mode=choice,gather=None if atlas is None else atlas.gather)
        outer=temp/a.key
        decision=dict(upstream=PIN,type="native_label_migration",requested=a.strategy,used=choice,
                      target_pixel_fraction_possible=density,auto_gate=a.max_active,
                      target_total_tiles=len(all_tiles),tiles_rasterized=len(selected),
                      lookup=reported_lookup,atlas_bytes=0 if atlas is None else atlas.bytes,
                      tiles_provably_zero=len(all_tiles)-len(active),seconds_including_export_verification=time.perf_counter()-t)
        (outer/"migration.json").write_text(json.dumps(decision,indent=2)+"\n")
        outer.rename(dest)
        return dict(decision=decision,dataset=meta)
    finally:
        shutil.rmtree(temp)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inkrelay",type=Path,required=True)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--upstream",type=Path,required=True)
    p.add_argument("--key",required=True)
    p.add_argument("--strategy",choices=("auto","sparse","dense"),default="auto")
    p.add_argument("--max-active",type=float,default=.60,
                   help="Conservatively fall back at higher active-pixel fractions; not a universal cost model")
    p.add_argument("--atlas-cap-mib",type=int,default=0,help="Optional decompressed packed-label atlas limit; 0 keeps streaming chunk-cache lookup")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    mount(a.upstream.resolve())
    sys.path.insert(0,str(a.inkrelay.resolve()))
    print(json.dumps(run(a),indent=2))
