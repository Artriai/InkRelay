"""Audit the split masks from disk and reproduce secondary summaries without network access."""

import json
import zlib
from pathlib import Path
from statistics import mean

import numpy as np

from relay import read


def audit(base):
    flags = read(base / "evidence/source_flags.json")
    pred = read(base / "evidence/prediction.json")
    ct = read(base / "evidence/ct.json")
    groups = read(base / "catalog.json")
    rows = []
    for k, d in groups.items():
        p = base / "data" / k
        m = read(p / "relay.json")
        positive = holdout = eligible = pos_eligible = supervised = 0
        for f in sorted((p / "supervision.zarr/0").glob("[0-9]*/[0-9]*")):

            def bits(plane):
                q = p / (plane + ".zarr") / "0" / f.parent.name / f.name
                if not q.exists():
                    return np.zeros(512 * 512, bool)
                return np.frombuffer(zlib.decompress(q.read_bytes()), "u1") > 0

            sup = bits("supervision")
            ink = bits("inklabels")
            val = bits("validation")
            supervised += int(sup.sum())
            positive += int((ink & sup).sum())
            holdout += int((sup & val).sum())
            if not flags[k]["suspected_mesh_disagreement"]:
                eligible += int((sup & ~val).sum())
                pos_eligible += int((sup & ~val & ink).sum())
        assert positive == m["target_positive_and_supervised"]
        assert holdout == (m["target_supervision_validation_intersection"] or 0)
        assert supervised == m["target_nonzero_px"][1]
        rows.append(
            dict(
                key=k,
                old_supervision=d["sup"],
                supervision=supervised,
                supervised_ink=positive,
                inherited_validation=holdout,
                has_validation="validation" in m["planes"],
                source_flagged=bool(flags[k]["suspected_mesh_disagreement"]),
                candidate=eligible,
                positive_candidate=pos_eligible,
            )
        )
    totals = {
        t: sum(r[t] for r in rows)
        for t in (
            "old_supervision",
            "supervision",
            "supervised_ink",
            "inherited_validation",
            "candidate",
            "positive_candidate",
        )
    }
    out = {"totals": totals, "sets": rows}
    for exclude, name in [(False, "all"), (True, "unflagged")]:

        def keep(r):
            return not (exclude and flags[r["key"]]["suspected_mesh_disagreement"])

        c = list(filter(keep, ct))
        a = list(filter(keep, pred))
        out[name] = {
            "ct_windows": len(c),
            "ct_means": {
                k: mean(v[k] for v in c) for k in ("resize", "affine", "relay")
            },
            "prediction_segments": len(a),
            "eligible_proxy_sites": sum(v["sampled_source"] for v in a),
            "paired_proxy_sites": sum(v["paired"] for v in a),
            "macro_auc": {
                k: mean(v[k]["auc"] for v in a)
                for k in ("original", "identity", "resize", "affine", "relay", "export")
            },
        }
    return out


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).resolve().parent), indent=2))
