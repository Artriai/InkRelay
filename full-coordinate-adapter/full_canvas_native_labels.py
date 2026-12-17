"""Lift sparse YX migrated labels into native ZYX storage, preserving compressed chunks."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import zlib

import numpy as np
import torch
import zarr

from official_transfer_comparison import PIN,mount,read

B=512
D=65
KEYS=("1667_0","0841_0")
ROLES={"inklabels":"inklabels","supervision":"supervision_mask","validation":"validation_mask"}


def write(dst,data):
    dst.parent.mkdir(parents=True,exist_ok=True)
    with dst.open("x") as h: json.dump(data,h,indent=2);h.write("\n")


def leaf(p):
    data=read(p/".zarray")
    assert (data["zarr_format"],data["dtype"],data["fill_value"],data["filters"],data["order"],data["dimension_separator"])==(2,"|u1",0,None,"C","/")
    assert data["compressor"]=={"id":"zlib","level":3}
    assert data["chunks"]==[B,B] and len(data["shape"])==2
    h,w=data["shape"]
    assert 0<h<=200000 and 0<w<=200000
    ct={}
    for q in p.glob("[0-9]*/[0-9]*"):
        y,x=int(q.parent.name),int(q.name)
        assert 0<=y*B<h and 0<=x*B<w
        ct[y,x]=q
    return data,ct


def decode(p):
    if p is None:return np.zeros((B,B),np.uint8)
    z=zlib.decompress(p.read_bytes())
    assert len(z)==B*B
    a=np.frombuffer(z,np.uint8).reshape(B,B)
    assert not np.any((a!=0)&(a!=255))
    return a


def lift(src,out,key,validation):
    """Ink/heldout leaf bytes copied exactly; trusted supervision computed per tile."""
    src=Path(src);out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    refs={role:leaf(src/(role+".zarr")/"0") for role in ROLES}
    h,w=refs["inklabels"][0]["shape"]
    assert all(ra[0]["shape"]==[h,w] for ra in refs.values())
    total={}
    written={}
    for role,name in ROLES.items():
        meta,tiles=refs[role]
        target=out/f"{key}_{name}.zarr"
        write(target/".zgroup",{"zarr_format":2})
        write(target/"0/.zarray",meta|dict(shape=[D,h,w],chunks=[1,B,B]))
        count=0;bytes_copied=0;copied=0;rewritten=0
        for (y,x),path in sorted(tiles.items()):
            dest=target/"0"/str(D//2)/str(y)/str(x)
            panel=decode(path)
            if role=="supervision":
                v=decode(refs["validation"][1].get((y,x)))!=0
                s=(panel!=0)&(v if validation else ~v)
                if not s.any():
                    continue
                added=(s.astype(np.uint8)*255)
                panel_same=np.array_equal(added,panel)
                panel=added
            else: panel_same=True
            dest.parent.mkdir(parents=True,exist_ok=True)
            if panel_same:
                shutil.copyfile(path,dest)
                assert hashlib.sha256(path.read_bytes()).digest()==hashlib.sha256(dest.read_bytes()).digest()
                copied+=1; bytes_copied+=dest.stat().st_size
            else:
                dest.write_bytes(zlib.compress(panel.tobytes(),level=3))
                rewritten+=1
            count+=int(np.count_nonzero(panel))
        total[name]=dict(nonzero=count,copied_compressed_chunks=copied,rewritten_chunks=rewritten,original_compressed_bytes_copied=bytes_copied)
        written[name]=target
    receipt=dict(key=key,shape=[D,h,w],center_label_plane=D//2,validation_only=validation,
        physical_label_payload_bytes=sum(f.stat().st_size for f in out.rglob("*") if f.is_file()),
        logical_label_slots=3*D*h*w,raw_ink_and_inherited_validation_bytes_reused=True,
        supervision_policy=("trusted AND inherited_validation" if validation else "trusted AND NOT inherited_validation"),
        planes=total)
    write(out/"conversion.json",receipt)
    return written,receipt


def check(a,output,scratch):
    from vesuvius.ink_detection.config import InkDataConfig
    from vesuvius.ink_detection.types import Segment,Patch
    from vesuvius.ink_detection.data.dataset import InkDataset
    from vesuvius.ink_detection.data.heldout import assert_heldout_isolated
    from vesuvius.ink_detection.volume_io import open_node

    reference=read(a.field_pack/"manifest.json")
    bridge=read(a.bridge/"bridge-results.json")
    recs={r["id"]:r for r in reference["records"] if r["key"] in KEYS}
    assert len(recs)==9
    for rec in bridge["assessed_windows"]:
        assert rec["id"] in recs and rec["status"]=="accepted"
    assert hashlib.sha256((a.field_pack/"data.npz").read_bytes()).hexdigest()==reference["fixture_sha256"]
    assert hashlib.sha256((a.bridge/"native-label-crops.npz").read_bytes()).hexdigest()==bridge["fixture_sha256"]
    points=np.load(a.field_pack/"data.npz",allow_pickle=False)
    wants=np.load(a.bridge/"native-label-crops.npz",allow_pickle=False)
    plans={}
    for k in KEYS:
        rows=[r for r in recs.values() if r["key"]==k]
        example=rows[0]
        validation=example["side"]=="validation"
        assert all(r["side"]==example["side"] and r["sample"]==example["sample"] for r in rows)
        src=a.exports/k/k
        info=read(src/"relay.json")
        assert info["source_labels"]==example["source_label_prefix"]
        assert info["target_shape_yx"]==example["chart_shape_zyx"][1:]
        assert info["target_render"] in example["source_ct_object"]
        lay,rc=lift(src,output/example["sample"]/k,k,validation)
        image=scratch/example["sample"]/k/(k+".zarr")
        shape=tuple(example["chart_shape_zyx"])
        image.parent.mkdir(parents=True,exist_ok=False)
        group=zarr.open_group(str(image),mode="w",zarr_format=2)
        ar=group.create_array("0",shape=shape,dtype="u1",chunks=(1,128,128),compressor=None,fill_value=0)
        for r in rows:
            xyz=r["source_origin_zyx"];tile=points[r["id"]+"_ct"]
            assert hashlib.sha256(tile.tobytes()).hexdigest()==r["ct_sha256"]
            assert xyz[0]+8==shape[0]//2
            ar[tuple(slice(i,i+d) for i,d in zip(xyz,tile.shape,strict=True))]=tile
        plans[k]=(example,rows,lay,rc,image)
    block=[]
    for k in KEYS:
        e,rows,lay,rc,image=plans[k]
        block.append(dict(segments_path=str(image.parent.parent),segments=[k],split=e["side"],sampling_scroll=e["sample"],
                          surface_volume_paths={k:str(image)},volume_scale="0"))
    cfg=InkDataConfig.from_mapping(dict(mode="flat",out_dir=str(scratch/"cache"),dataloader_workers=0,
        patch_size=reference["patch_shape_zyx"],patch_overlap=1.0,patch_min_labeled_coverage=.05,image_normalization="none",
        datasets=block,label_version="v1",seed=42))
    segments=[]
    patches=[]
    order=[]
    for i,k in enumerate(KEYS):
        ex,rr,lay,rc,image=plans[k]
        ss=Segment(data_config=cfg,source=cfg.datasets[i],dataset_idx=i,segment_relpath=k,segment_name=k,segment_dir=image.parent,
            image_volume=image,inklabels=lay["inklabels"],supervision_mask=lay["supervision_mask"],validation_mask=lay["validation_mask"])
        segments.append(ss)
        for r in rr:
            xyz=tuple(r["source_origin_zyx"]);end=tuple(x+d for x,d in zip(xyz,cfg.patch_size,strict=True))
            patches.append(Patch(segment=ss,bbox=xyz+end,is_validation=r["side"]=="validation"))
            order.append(r)
    ds=InkDataset(cfg,patches=patches,segments=segments,do_augmentations=False)
    official=assert_heldout_isolated(ds.training_patches,ds.validation_patches,cfg,segments)
    refs={r["id"]:r for r in bridge["assessed_windows"]}
    scores=[]
    for i,r in enumerate(order):
        n=r["id"]
        expected=refs[n]
        sup=wants[n+"_supervision"]>0
        val=wants[n+"_validation"]>0
        ink=wants[n+"_inklabels"]>0
        active=sup & (val if r["side"]=="validation" else ~val)
        assert r["side"]!="train" or not val.any()
        row=ds[i]
        np.testing.assert_array_equal(row["image"][0].numpy(),points[n+"_ct"])
        for k,plane in (("inklabels",ink),("supervision_mask",active)):
            arr=row[k][0].numpy()>0
            assert not np.delete(arr,8,axis=0).any()
            np.testing.assert_array_equal(arr[8],plane)
        p=int((ink&active).sum());n0=int((~ink&active).sum());u=int((~active).sum())
        assert (p,n0,u)==(expected["new_positive"],expected["new_negative"],expected["new_ignore"])
        scores.append(dict(id=n,scene_origin=list(r["source_origin_zyx"]),side=r["side"],positive=p,negative=n0,ignored=u))
    assert len(ds)==9 and official["shared_assets"]==0
    try:
        invalid=replace(cfg,datasets=(cfg.datasets[0],replace(cfg.datasets[1],sampling_scroll=cfg.datasets[0].sampling_scroll)))
        assert_heldout_isolated(ds.training_patches,ds.validation_patches,invalid,segments)
    except ValueError as ex:
        assert "shared:" in str(ex)
    else: raise AssertionError("Shared specimen passed the guard")
    # Exercise both real shifted depths without substituting marker CT.
    # Explicit patch bbox remains 17 slices; effective tensor is 15.
    import random
    jcfg=replace(cfg,patch_size=(15,128,128),
                 jitter=replace(cfg.jitter,enabled=True,window_depth=15,max_offset=1,probability=1.0),
                 augmentation=replace(cfg.augmentation,disabled=True))
    changed_segments=[replace(s,data_config=jcfg) for s in segments]
    branch={s.cache_key:s for s in changed_segments}
    jpatches=[replace(p,segment=branch[p.segment.cache_key]) for p in patches]
    jds=InkDataset(jcfg,patches=jpatches,segments=changed_segments,do_augmentations=True)
    jproof=[]
    for i,r in enumerate(order):
        n=r["id"]
        ct=points[n+"_ct"]
        val=wants[n+"_validation"]>0
        active=(wants[n+"_supervision"]>0) & (val if r["side"]=="validation" else ~val)
        ink=wants[n+"_inklabels"]>0
        target_offsets=((0,-1),(0,1)) if r["side"]=="validation" else ((-1,-1),(0,0),(1,1))
        for off,would_offset in target_offsets:
            seed=None
            for j in range(100):
                prng=random.Random(j)
                prng.random()
                if prng.randint(-1,1)==would_offset:
                    seed=j
                    break
            assert seed is not None
            random.seed(seed)
            sample=jds[i]
            np.testing.assert_array_equal(sample["image"][0].numpy(),ct[1+off:16+off])
            for role,want in (("inklabels",ink),("supervision_mask",active)):
                arr=sample[role][0].numpy()>0
                assert arr.shape==(15,128,128)
                assert not np.delete(arr,7-off,axis=0).any()
                np.testing.assert_array_equal(arr[7-off],want)
            jproof.append(dict(id=n,offset=off,rng_offset_if_enabled=would_offset,actual_depth=15,center_tensor_plane=7-off))
    assert len(jproof)==22

    return dict(upstream_pin=PIN,native_backend=open_node.__module__,model_steps=0,
        format="full XY extent, virtual 65-depth labels, real supplied CT windows in full chart coordinates",
        raw_ct_materialized_patches=9,automatic_discovery_used=False,
        guard_negative_duplicate_specimen=True,isolation=official,depth_shift_controls=jproof,
        conversion=[p[3] for p in plans.values()],validated_windows=scores)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--field-pack",type=Path,required=True)
    p.add_argument("--bridge",type=Path,required=True)
    p.add_argument("--exports",type=Path,required=True)
    p.add_argument("--upstream",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    mount(a.upstream.resolve())
    assert torch.version.cuda is None
    a.out.mkdir(exist_ok=False)
    with TemporaryDirectory(prefix="inkrelay-absolute-layout-") as temp:
        result=check(a,a.out/"labels",Path(temp))
    write(a.out/"full-coordinate-audit.json",result)
    print(json.dumps(result,indent=2))
