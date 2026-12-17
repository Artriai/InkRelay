"""Feed newly migrated exact native labels back into the real December trainer's reader."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import zarr

from official_transfer_comparison import PIN, mount, read


SET_ORDER={"1667_0":"train","0841_0":"validation"}
LABELS=("inklabels","supervision","validation")
MIN_VALID=0.05


def raw_fingerprint(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def view_native_masks(directory):
    from vc_reader.reader import open_node
    pairs={}
    for key in LABELS:
        group=directory/(key+".zarr")
        py=zarr.open_array(str(group/"0"),mode="r")
        native=open_node(str(group))["0"]
        assert tuple(native.shape)==tuple(py.shape) and np.dtype(native.dtype)==np.dtype(py.dtype)==np.uint8
        pairs[key]=(native,py)
    return pairs


def produce(field, exports):
    raw=read(field/"manifest.json")
    payload=(field/"data.npz").read_bytes()
    assert hashlib.sha256(payload).hexdigest()==raw["fixture_sha256"]
    source=np.load(field/"data.npz",allow_pickle=False)
    dims=tuple(raw["patch_shape_zyx"])
    area=int(np.prod(dims[1:]))
    bound={}
    for key,side in SET_ORDER.items():
        pre=exports/key/key
        info=read(pre/"relay.json")
        assert set(info["planes"])==set(LABELS)
        layout=view_native_masks(pre)
        bound[key]=(side,info,layout)
    accepted=[]
    totals={s:dict(patches=0,positive=0,negative=0,ignored=0) for s in SET_ORDER.values()}
    rows=[]
    cropped={}
    only_labels={}
    for plan in raw["records"]:
        key=plan["key"]
        if key not in bound: continue
        side,info,layout=bound[key]
        assert side==plan["side"] and info["sample"]==plan["sample"]
        assert info["target_render"] in plan["source_ct_object"]
        assert info["source_labels"]==plan["source_label_prefix"]
        assert info["target_shape_yx"]==plan["chart_shape_zyx"][1:]
        _,y,x=plan["source_origin_zyx"]
        n=plan["id"]
        h,w=dims[1:]
        assert 0 <= y <= info["target_shape_yx"][0]-h and 0 <= x <= info["target_shape_yx"][1]-w
        masks={}
        for label,(native,py) in layout.items():
            sli=np.s_[y:y+h,x:x+w]
            values=np.asarray(native[sli])
            np.testing.assert_array_equal(values,np.asarray(py[sli]))
            assert values.shape==(h,w) and set(np.unique(values))<={0,255}
            masks[label]=values
        ct=source[n+"_ct"]
        assert ct.shape==dims and ct.dtype==np.uint8 and raw_fingerprint(ct)==plan["ct_sha256"]
        positive,supervised,held=[masks[name]>0 for name in LABELS]
        trusted=(supervised & ~held) if side=="train" else (supervised & held)
        ng=int(np.count_nonzero(~positive & trusted))
        ps=int(np.count_nonzero(positive & trusted))
        status=("reject_inherited_validation_footprint" if side=="train" and held.any() else
                "reject_low_trusted_coverage" if (ps+ng)/area<MIN_VALID else "accepted")
        r=dict(id=n,key=key,side=side,status=status,ct_sha256=plan["ct_sha256"],target_clip_yx=[y,y+h,x,x+w],
               new_positive=ps,new_negative=ng,new_ignore=area-ps-ng,
               inherited_validation=int(held.sum()),trusted_validation=int((held & supervised).sum()))
        for label,arr in masks.items():
            r[label+"_changed_vs_old_inkrelay"]=int(np.count_nonzero(arr!=source[n+"_"+label]))
        rows.append(r)
        if status!="accepted": continue
        assert side!="train" or not held.any()
        rec=dict(plan)
        rec.update(mask_sha256={k:raw_fingerprint(v) for k,v in masks.items()})
        accepted.append(rec)
        cropped[n+"_ct"]=ct
        for k,v in masks.items():
            cropped[n+"_"+k]=v
            only_labels[n+"_"+k]=v
        for k,v in dict(patches=1,positive=ps,negative=ng,ignored=area-ps-ng).items():
            totals[side][k]+=v
    assert len(rows)==9 and all(t["patches"]>0 for t in totals.values())
    updated=raw|{"records":accepted,"totals":totals,"total_training_records":totals["train"]["patches"],
                "total_validation_records":totals["validation"]["patches"]}
    return cropped,only_labels,updated,rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--field-pack",type=Path,required=True)
    p.add_argument("--exports",type=Path,required=True)
    p.add_argument("--upstream",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    mount(args.upstream.resolve())
    sys.path.insert(0,str(args.field_pack.resolve()))
    import audit_holdout as a
    a.PIN=PIN
    values,labels,manifest,rows=produce(args.field_pack,args.exports)
    with TemporaryDirectory(prefix="inkrelay-native-new-crops-") as temp:
        report=a.audit(Path(temp)/"zarr",values,manifest,args.upstream/"vesuvius/src/vesuvius")
    args.out.mkdir(parents=True,exist_ok=False)
    path=args.out/"native-label-crops.npz"
    np.savez_compressed(path,**labels)
    data=dict(upstream=PIN,source="full exact native T2 migrated masks",native_zarr_direct_slice_python_crosscheck=True,
              mask_fixture_without_duplicate_ct=path.name,fixture_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
              assessed_windows=rows,official=report)
    s=json.dumps(data,indent=2)+"\n"
    (args.out/"bridge-results.json").write_text(s)
    print(s,end="")
