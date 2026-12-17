"""Experiment: bounded decompressed sparse atlas with one categorical gather."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from official_transfer_comparison import PIN, build, mount, read, surfaces
from sparse_official import plan_tiles, sparse_read, target_boxes

B=512
TILE=B*B


class Atlas:
    def __init__(self, masks, limit_mib=256):
        h,w=map(int,masks.shape)
        nr,nc=(h+B-1)//B,(w+B-1)//B
        keys=masks.keys
        payload=(1+len(keys))*TILE
        if payload+8*nr*nc > limit_mib*(1<<20):
            raise MemoryError("Requested packed-label atlas exceeds the explicit memory ceiling")
        self.width,self.height,self.nc=w,h,nc
        self.buffer=np.zeros(payload,np.uint8)
        self.lookup=np.zeros(nr*nc,np.int64)
        for slot,(y,x) in enumerate(keys,1):
            if not (0<=y<nr and 0<=x<nc):
                raise ValueError("Unexpected source tile outside atlas shape")
            base=slot*TILE
            self.buffer[base:base+TILE]=masks.tile(y,x).ravel()
            self.lookup[y*nc+x]=base
        masks.tile.cache_clear()
        self.bytes=payload+self.lookup.nbytes

    def gather(self, source_indices, validity):
        result=np.zeros(source_indices.shape,np.uint8)
        live=validity!=0
        index=source_indices[live]
        if not index.size:
            return result
        if index.min()<0 or index.max()>=self.width*self.height:
            raise ValueError("Official index outside verified label canvas")
        yy,xx=np.divmod(index,self.width)
        base=self.lookup[(yy>>9)*self.nc+(xx>>9)]
        result[live]=self.buffer[base+((yy&511)<<9)+(xx&511)]
        return result


def check(k, original, cache):
    from relay import Masks
    d=read(original/"catalog.json")[k]
    ih={r["path"]:r["sha256"] for r in read(original/"inputs.json")["files"]}
    native,ss,shape,_=build(d,cache,surfaces(d,cache,ih))
    m=Masks(d,cache)
    assert tuple(m.shape)==tuple(ss)
    t=time.perf_counter()
    atlas=Atlas(m)
    init=time.perf_counter()-t
    choices=plan_tiles(native,m.keys,ss,shape)
    std=fast=ras=0.
    pixels=0
    hash_result=hashlib.sha256()
    for j,box in enumerate(choices):
        t=time.perf_counter()
        r=native.rasterize(box)
        ras+=time.perf_counter()-t
        inputs=r.source_indices,r.validity
        methods=(("atlas",atlas.gather),("std",lambda x,y:sparse_read(m,x,y)))
        if j%2: methods=tuple(reversed(methods))
        vals={}
        for mode,fn in methods:
            t=time.perf_counter()
            vals[mode]=fn(*inputs)
            seconds=time.perf_counter()-t
            if mode=="std": std+=seconds
            else: fast+=seconds
        assert np.array_equal(vals["atlas"],vals["std"])
        hash_result.update(vals["atlas"].tobytes())
        pixels+=vals["atlas"].size
    return dict(key=k,planned_tiles=len(choices),all_tiles=len(target_boxes(shape)),matched_positions=pixels,digest=hash_result.hexdigest(),
                atlas_bytes=atlas.bytes,atlas_build_seconds=init,legacy_lookup_seconds=std,atlas_lookup_seconds=fast,native_raster_seconds=ras,
                lookup_only_speedup=std/fast,step_speedup_including_build_and_raster=(std+ras)/(fast+ras+init))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inkrelay",type=Path,required=True)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--upstream",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    mount(a.upstream.resolve())
    sys.path.insert(0,str(a.inkrelay.resolve()))
    rows=[]
    for k in ("0139_2","0139_29","0841_0","1667_0"):
        row=check(k,a.inkrelay,a.cache)
        rows.append(row)
        print(json.dumps(row),flush=True)
    with a.out.open("x") as f:
        json.dump(dict(official=PIN,results=rows),f,indent=2);f.write("\n")
