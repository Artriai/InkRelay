"""Independently verify the full native label layout, including zero depth fills."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import zarr

B=512
LEVELS=("inklabels","supervision","validation")
TO={"inklabels":"inklabels","supervision":"supervision_mask","validation":"validation_mask"}


def get(path):
    return zarr.open_array(str(path),mode="r")


def present(root):
    return {(int(f.parent.name),int(f.name)):f for f in root.glob("[0-9]*/[0-9]*")}


def verify(converted, origin):
    rows=[]
    for sample in ("PHerc1667","PHerc0841"):
        directory=converted/sample
        (keys,)=([p.name for p in directory.iterdir() if p.is_dir()],)
        assert len(keys)==1
        key=keys[0]
        lo=directory/key
        src=origin/key/key
        official=json.loads((lo/"conversion.json").read_bytes())
        dst_arrays={}
        src_arrays={}
        target_labels={}
        prev_labels={}
        for role in LEVELS:
            lvl=lo/(key+"_"+TO[role]+".zarr")/"0"
            before=src/(role+".zarr")/"0"
            src_arrays[role]=get(before)
            dst_arrays[role]=get(lvl)
            prev_labels[role]=present(before)
            real=[j for j in lvl.iterdir() if j.is_dir()]
            assert [j.name for j in real]==["32"]
            target_labels[role]=present(lvl/"32")
            assert (dst_arrays[role].shape,dst_arrays[role].chunks,dst_arrays[role].fill_value)==((65,*src_arrays[role].shape),(1,B,B),0)
            assert not dst_arrays[role][31,:7,:14].any() and not dst_arrays[role][33,:7,:14].any()
        h,w=src_arrays["inklabels"].shape
        counts={}
        identical=0
        for role in LEVELS:
            keys=prev_labels[role].keys() | target_labels[role].keys()
            pop=0
            if role!="supervision":
                assert prev_labels[role].keys()==target_labels[role].keys()
            for jy,ix in sorted(keys):
                y,x=jy*B,ix*B
                q=np.s_[y:min(y+B,h),x:min(x+B,w)]
                expect=src_arrays[role][q]!=0
                actual=dst_arrays[role][(32,*q)]
                if role=="supervision":
                    val=src_arrays["validation"][q]!=0
                    expect &= val if official["validation_only"] else ~val
                else:
                    oa,nb=prev_labels[role][jy,ix],target_labels[role][jy,ix]
                    assert hashlib.sha256(oa.read_bytes()).digest()==hashlib.sha256(nb.read_bytes()).digest()
                    identical+=1
                assert set(np.unique(actual))<={0,255}
                np.testing.assert_array_equal(actual!=0,expect)
                pop+=int(expect.sum())
            counts[TO[role]]=pop
        assert counts=={r:v["nonzero"] for r,v in official["planes"].items()}
        rows.append(dict(sample=sample,key=key,nonzero_by_role=counts,unchanged_raw_ink_and_validation_chunks=identical,
                         all_stored_tiles_checked=True,missing_depth_value=0))
    return dict(whole_label_storage_verified=True,arrays=rows,zarr=zarr.__version__)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--converted",type=Path,required=True)
    p.add_argument("--origin",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(verify(a.converted,a.origin),indent=2))
