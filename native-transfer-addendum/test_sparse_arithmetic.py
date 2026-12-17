"""Stress the sparse gate against the pinned C++ arithmetic, including edges and holes."""
import argparse
import ctypes as ct
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sparse_official import CHUNK, plan_tiles, target_boxes

def prototype(lib):
    fn=ct.CDLL(str(lib.resolve())).probe_many
    ptr=lambda dt: np.ctypeslib.ndpointer(dtype=dt,flags="C_CONTIGUOUS")
    fn.argtypes=[ptr(np.float32)]*2+[ptr(np.uint8)]+[ptr(np.int64)]*2+[ct.c_int64]+[ct.c_int]*8+[ptr(np.int64)]
    fn.restype=None
    return fn

def one(fn,n,old,new,tg,sg,holes):
    rng=np.random.default_rng(n)
    coords=np.mgrid[0:tg[0],0:tg[1]].astype(float)
    uv=(coords+0.5)*np.asarray(sg)[:,None,None]/np.asarray(tg)[:,None,None]
    uv=np.minimum(uv,np.asarray(sg)[:,None,None]-0.000026)
    uv+=np.asarray(sg)[:,None,None]*0.02*np.sin(coords*.41+coords[::-1]*.03)
    uv=np.clip(uv,-.001,np.asarray(sg)[:,None,None]-.000003).astype(np.float32)
    ok=np.ones(tg,np.uint8)
    if holes:
        ok[rng.random(tg)<=.044]=0
        uv[:,ok==0]=np.nan
    source_xyz=np.empty((1,*sg,3),dtype=np.float32)
    arrays=[None]*3+[source_xyz,None,uv[0],uv[1],ok>0]+[np.empty(0)]*4
    native=SimpleNamespace(sampler=SimpleNamespace(arrays=arrays,offset=(0.0,0.0)))
    sh=(np.asarray(old)+CHUNK-1)//CHUNK
    keys=list(zip(rng.integers(0,sh[0],max(1,int(sh[0]*sh[1]*.047))),
                  rng.integers(0,sh[1],max(1,int(sh[0]*sh[1]*.047)))))
    sources=set(keys)
    selected=set(plan_tiles(native,sources,old,new))
    full=target_boxes(new)
    small=new[0]*new[1]<=4_000_000
    if small:
        yy,xx=np.repeat(np.arange(new[0]),new[1]), np.tile(np.arange(new[1]),new[0])
    else:
        y,x=np.mgrid[0:new[0]:CHUNK,0:new[1]:CHUNK].reshape(2,-1)
        yy=np.concatenate([y,np.minimum(y+CHUNK-1,new[0]-1),rng.integers(0,new[0],500000)])
        xx=np.concatenate([x,np.minimum(x+CHUNK-1,new[1]-1),rng.integers(0,new[1],500000)])
    yy,xx=np.ascontiguousarray(yy,dtype=np.int64),np.ascontiguousarray(xx,dtype=np.int64)
    out=np.empty(len(yy),np.int64)
    fn(uv[0],uv[1],ok,yy,xx,len(yy),*tg,*sg,*new,*old,out)
    live=out>=0
    kk=np.zeros(tuple(sh),bool)
    for i in sources:kk[i]=True
    active=np.flatnonzero(live)
    iy,ix=out[active]//old[1],out[active]%old[1]
    active=active[kk[iy//CHUNK,ix//CHUNK]]
    for i,j in set(zip(yy[active]//CHUNK,xx[active]//CHUNK)):
        y,x=i*CHUNK,j*CHUNK
        assert (y,min(new[0],y+CHUNK),x,min(new[1],x+CHUNK)) in selected
    native.sampler.offset=(-1.0,0.0)
    try:
        plan_tiles(native,sources,old,new)
    except ValueError:
        pass
    else:
        raise AssertionError("Should refuse unsupported offsets")
    return dict(seed=n,output_shape=list(new),tested_positions=len(yy),occupied_hits=len(active),
                target_tiles=len(full),scheduled_tiles=len(selected),no_false_skip=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--probe-library",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    fn=prototype(a.probe_library)
    r=[one(fn,42,(2207,2823),(1097,2432),(25,18),(51,67),False),
       one(fn,99,(4722,1865),(1662,2164),(52,28),(63,45),True),
       one(fn,285,(194731,199991),(183277,199993),(103,88),(125,76),True)]
    s=json.dumps(r,indent=2)+"\n"
    a.out.write_text(s)
    print(s,end="")

