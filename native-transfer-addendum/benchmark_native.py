"""Time reversible, matched CPU raster+categorical lookup runs, excluding I/O exports."""
import argparse
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np

from official_transfer_comparison import PIN, build, mount, read, surfaces
from sparse_official import plan_tiles, sparse_read, target_boxes

KEYS=("0139_2","0139_29","0841_0")


def bench(k, original, cache, pairs):
    from relay import Masks
    d=read(original / "catalog.json")[k]
    assert read(original / "evidence/source_flags.json")[k]["suspected_mesh_disagreement"] is not True
    ih={r["path"]:r["sha256"] for r in read(original / "inputs.json")["files"]}
    t=time.perf_counter()
    ram,old_shape,shape,_=build(d,cache,surfaces(d,cache,ih))
    map_s=time.perf_counter()-t
    masks=Masks(d,cache)
    dense=target_boxes(shape)
    t=time.perf_counter()
    sparse=plan_tiles(ram,masks.keys,old_shape,shape)
    plan_s=time.perf_counter()-t
    assert sparse
    methods={"dense":dense,"sparse":sparse}
    def run(tiles):
        masks.tile.cache_clear()
        t=time.perf_counter()
        n=0
        for box in tiles:
            out=ram.rasterize(box)
            n+=np.count_nonzero(sparse_read(masks,out.source_indices,out.validity))
        return (time.perf_counter()-t,int(n))
    # Prime the C++/Python caches, then clear the decompressed mask cache on every run.
    run([sparse[len(sparse)//2]])
    compar=[]
    for j in range(pairs):
        seq=("dense","sparse") if j%2==0 else ("sparse","dense")
        rec={m:run(methods[m]) for m in seq}
        assert rec["dense"][1]==rec["sparse"][1]
        compar.append(dict(order=seq,dense_seconds=rec["dense"][0],sparse_seconds=rec["sparse"][0],pixel_count=rec["dense"][1]))
        print(k,j+1,compar[-1],flush=True)
    md={m:statistics.median(r[m+"_seconds"] for r in compar) for m in methods}
    return dict(key=k,attempts=compar,median_seconds=md,map_preparation_seconds=map_s,plan_seconds=plan_s,
                speedup_matched_step_including_plan=md["dense"]/(md["sparse"]+plan_s))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inkrelay",type=Path,required=True)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--upstream",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    mount(a.upstream.resolve())
    sys.path.insert(0,str(a.inkrelay.resolve()))
    with a.out.open("x") as f:
        records=[bench(k,a.inkrelay,a.cache,2 if k=="0841_0" else 3) for k in KEYS]
        json.dump(dict(upstream=PIN,matched_step="warm native raster and packed categorical read and population count, without shared map preparation or export",records=records),f,indent=2)
        f.write("\n")
