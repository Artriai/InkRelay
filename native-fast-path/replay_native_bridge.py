"""Offline replay of native migration bridge crop categories and frozen CT provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def verify(field, bridge):
    pf=field/"data.npz"
    first=json.loads((field/"manifest.json").read_bytes())
    evidence=json.loads((bridge/"bridge-results.json").read_bytes())
    second=bridge/"native-label-crops.npz"
    assert hashlib.sha256(pf.read_bytes()).hexdigest()==first["fixture_sha256"]
    assert hashlib.sha256(second.read_bytes()).hexdigest()==evidence["fixture_sha256"]
    trace={r["id"]:r for r in first["records"]}
    sums={s:dict(patches=0,positive=0,negative=0,ignored=0) for s in ("train","validation")}
    spec={s:set() for s in sums}
    members=set()
    with np.load(pf,allow_pickle=False) as ct, np.load(second,allow_pickle=False) as migrated:
        for e in evidence["assessed_windows"]:
            n=e["id"]
            rec=trace[n]
            v=ct[n+"_ct"]
            assert e["key"]==rec["key"] and e["side"]==rec["side"]
            assert hashlib.sha256(v.tobytes()).hexdigest()==rec["ct_sha256"]==e["ct_sha256"]
            assert v.shape==(17,128,128) and v.dtype==np.uint8
            if e["status"]!="accepted":
                continue
            raw=[]
            for role in ("inklabels","supervision","validation"):
                key=n+"_"+role
                p=migrated[key]
                assert p.shape==(128,128) and p.dtype==np.uint8 and set(np.unique(p))<={0,255}
                assert np.count_nonzero(ct[key]!=p)==e[role+"_changed_vs_old_inkrelay"]
                raw.append(p!=0)
                members.add(key)
            ink,sup,held=raw
            side=e["side"]
            spec[side].add(rec["sample"])
            assert rec["id"]==n and e["inherited_validation"]==np.count_nonzero(held)
            if side=="train":
                assert not held.any()
                active=sup & ~held
            else:
                active=sup & held
            result=dict(patches=1,positive=int(np.count_nonzero(ink & active)),negative=int(np.count_nonzero(~ink & active)),
                        ignored=int(np.count_nonzero(~active)))
            assert [result[k] for k in ("positive","negative","ignored")]==[e["new_"+k] for k in ("positive","negative","ignore")]
            for k,v in result.items():
                sums[side][k]+=v
        assert members==set(migrated.files)
    assert not spec["train"]&spec["validation"]
    for side,row in sums.items():
        ref=evidence["official"]["official_data_splits"][side]
        assert all(ref[k]==v for k,v in row.items())
    return dict(native_crop_counts_replayed=sums,separate_specimens={k:sorted(v) for k,v in spec.items()},assets_verified=len(members),
                performed_new_native_inference=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--field-pack",type=Path,required=True)
    p.add_argument("--bridge",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(verify(a.field_pack,a.bridge),indent=2))
