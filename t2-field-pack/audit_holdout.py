"""Validate a small physical-scroll holdout through the real official loader.

This materializes temporary flat Zarr pairs, checks all 39, and never trains a model.
"""

import argparse
import hashlib
import importlib.machinery as machinery
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch
import zarr
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
PIN = "1bb4619d1ddb07a5a494f093882b297ccee92a65"


def req(x, message):
    if not bool(x):
        raise AssertionError(message)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def mount_verified_upstream():
    frozen = ROOT / "upstream"
    m = read(frozen / "source-manifest.json")
    req(m["commit"] == PIN and len(m["files"]) == 47, "Unexpected upstream manifest")
    for n in m["files"]:
        p = (frozen / n["path"]).resolve()
        req(p.is_relative_to(frozen), "Unsafe manifest path")
        req(sha(p.read_bytes()) == n["sha256"], "Upstream code changed")
    code = frozen / "vesuvius/src/vesuvius"
    for name in ("vesuvius", "vesuvius.data", "vesuvius.models"):
        req(name not in sys.modules, f"Previously imported {name}")
        mod = ModuleType(name)
        mod.__path__ = [str(code.joinpath(*name.split(".")[1:]))]
        mod.__spec__ = machinery.ModuleSpec(name, loader=None, is_package=True)
        mod.__spec__.submodule_search_locations = mod.__path__
        mod.__package__ = name
        sys.modules[name] = mod
    return code


def stage_file(buffer, roles, stage, manifest):
    def zwrite(p, array):
        g = zarr.open_group(str(p), mode="w", zarr_format=2)
        g.create_array("0", data=array, chunks=array.shape, compressor=None)

    a0 = manifest["patch_shape_zyx"]
    result = {}
    side_by_object = {}
    known_assets = set()
    for rec in manifest["records"]:
        sample = rec["sample"]
        side = rec["side"]
        req(side_by_object.setdefault(sample, side) == side, "Physical sample leak")
        req(rec["source_ct_object"] not in known_assets, "Duplicate original CT object")
        known_assets.add(rec["source_ct_object"])
        n = rec["id"]
        ix = stage / sample / n
        req(Path(n).name == n and "/" not in sample, "Unsafe patch id")
        ix.mkdir(parents=True, exist_ok=False)
        ct = buffer[n + "_ct"]
        req(list(ct.shape) == a0 and ct.dtype == np.uint8, "Bad CT layout")
        req(sha(ct.tobytes()) == rec["ct_sha256"], "CT checksum mismatch")
        zwrite(ix / (n + ".zarr"), ct)
        masks = {}
        for k in ("inklabels", "supervision", "validation"):
            v = buffer[f"{n}_{k}"]
            req(
                list(v.shape) == a0[1:]
                and v.dtype == np.uint8
                and set(np.unique(v)) <= {0, 255},
                "Invalid raw label plane",
            )
            req(sha(v.tobytes()) == rec["mask_sha256"][k], "Label checksum mismatch")
            masks[k] = v > 0
        s = masks["supervision"]
        held = masks["validation"]
        req(
            side != "train" or not np.any(held),
            "Training footprint touches inherited validation",
        )
        active = s & ~held if side == "train" else s & held
        oldval = s & held
        for key, plane in (
            ("inklabels", masks["inklabels"]),
            ("supervision_mask", active),
            ("validation_mask", oldval),
        ):
            a = np.zeros(a0, dtype=np.uint8)
            a[len(a) // 2] = np.asarray(plane, dtype=np.uint8) * 255
            zwrite(ix / (n + "_" + key + ".zarr"), a)
        result[n] = (sample, rec, active)
    cfg = []
    for sample, side in sorted(side_by_object.items()):
        names = sorted(n for n, (p, _, __) in result.items() if p == sample)
        cfg.append(
            dict(
                segments_path=str(stage / sample),
                segments=names,
                split=side,
                sampling_scroll=sample,
                surface_volume_paths={
                    n: str(stage / sample / n / (n + ".zarr")) for n in names
                },
                volume_scale="0",
            )
        )
    return cfg, result


def audit(stage, values, manifest, code, write_config=None):
    from vesuvius.ink_detection.config import InkDataConfig
    from vesuvius.ink_detection.data import dataset as official
    from vesuvius.ink_detection.data.dataset import InkDataset
    from vesuvius.ink_detection.data.heldout import assert_heldout_isolated

    req(
        Path(official.__file__).resolve()
        == (code / "ink_detection/data/dataset.py").resolve(),
        "Not the fixed official loader",
    )
    req(
        not torch.cuda.is_available() and torch.version.cuda is None,
        "Require actual CPU build",
    )
    stage.mkdir(exist_ok=False)
    config, provenance = stage_file(values, None, stage, manifest)
    authored = dict(
        mode="flat",
        out_dir=str(stage / "cache"),
        dataloader_workers=0,
        patch_size=manifest["patch_shape_zyx"],
        patch_overlap=1.0,
        patch_min_labeled_coverage=0.05,
        image_normalization="none",
        datasets=config,
        label_version="v1",
        seed=42,
    )
    if write_config is not None:
        write_config.write_text(json.dumps(authored, indent=2) + "\n")
    config = InkDataConfig.from_mapping(authored)
    ds = InkDataset(config, do_augmentations=False)
    isolated = assert_heldout_isolated(
        ds.training_patches, ds.validation_patches, config, ds.segments
    )
    req(
        len(ds.segments) == len(manifest["records"]),
        "Not all planned CT patches discovered",
    )
    req(
        len(ds.training_patches) == manifest["total_training_records"],
        "Lost training ROI",
    )
    req(
        len(ds.validation_patches) == manifest["total_validation_records"],
        "Lost validation ROI",
    )
    # Exercise upstream whole-object guard without reading/training on an invalid split.
    train = next(s.sampling_scroll for s in config.datasets if s.split == "train")
    bad = replace(
        config,
        datasets=tuple(
            replace(s, sampling_scroll=train) if s.split == "validation" else s
            for s in config.datasets
        ),
    )
    checked = False
    try:
        assert_heldout_isolated(
            ds.training_patches, ds.validation_patches, bad, ds.segments
        )
    except ValueError as e:
        req("shared:" in str(e), "Wrong physical-overlap error")
        checked = True
    req(checked, "Official guard allowed a duplicate specimen")
    scores = {}
    seen_ct = set()
    for side, patches in (
        ("train", ds.training_patches),
        ("validation", ds.validation_patches),
    ):
        part = InkDataset(
            config, do_augmentations=False, patches=patches, segments=ds.segments
        )
        counts = dict(patches=0, positive=0, negative=0, ignored=0)
        by_specimen = {}
        for patch, batch in zip(
            patches,
            DataLoader(part, batch_size=1, shuffle=False, num_workers=0),
            strict=True,
        ):
            name = patch.segment.segment_name
            specimen, rec, active = provenance[name]
            req(
                rec["side"] == side and patch.is_validation == (side == "validation"),
                "Patch crossed split",
            )
            req(
                patch.bbox == (0, 0, 0, *manifest["patch_shape_zyx"]),
                "Wrong patch origin or shape",
            )
            ct = batch["image"][0, 0].numpy()
            req(
                np.array_equal(ct, values[name + "_ct"]),
                "Loader reordered or padded CT",
            )
            req(batch["image"].device.type == "cpu", "Expected CPU tensor")
            a = batch["inklabels"][0, 0].numpy()
            s = batch["supervision_mask"][0, 0].numpy()
            req(
                np.all(np.delete(a, len(a) // 2, axis=0) == 0)
                and np.all(np.delete(s, len(s) // 2, axis=0) == 0),
                "False supervision in depth",
            )
            lab = a.max(0) > 0
            sup = s.max(0) > 0
            req(np.array_equal(sup, active), "Loader mask differs from frozen plan")
            req(
                np.array_equal(lab, values[name + "_inklabels"] > 0),
                "Loader labels differ",
            )
            if side == "train":
                req(
                    not np.any((values[name + "_validation"] > 0) & sup),
                    "Inherited validation leaked",
                )
            source_sha = sha(np.asarray(ct, dtype=np.uint8).tobytes())
            req(source_sha not in seen_ct, "Duplicate CT patch")
            seen_ct.add(source_sha)
            single = dict(
                patches=1,
                positive=int(np.count_nonzero(lab & sup)),
                negative=int(np.count_nonzero(~lab & sup)),
                ignored=int(np.count_nonzero(~sup)),
            )
            sub = by_specimen.setdefault(specimen, {k: 0 for k in counts})
            for k, v in single.items():
                counts[k] += v
                sub[k] += v
        req(
            all(manifest["totals"][side][k] == v for k, v in counts.items()),
            "Wrong counts",
        )
        scores[side] = dict(**counts, by_specimen=by_specimen)
    return dict(
        upstream_commit=PIN,
        upstream_loader_file_sha256=sha(Path(official.__file__).read_bytes()),
        python=sys.version.split()[0],
        torch=torch.__version__,
        zarr=zarr.__version__,
        cuda=torch.cuda.is_available(),
        real_ct_label_patches=len(ds),
        per_specimen_guard_succeeded=True,
        duplicate_specimen_negative_test=True,
        official_isolation=isolated,
        official_data_splits=scores,
        train_validation_image_overlap_across_specimens=0,
        model_steps=0,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path)
    ap.add_argument(
        "--keep-layout",
        type=Path,
        help="Optional new local staging directory for real tutorial data",
    )
    args = ap.parse_args()
    m = read(ROOT / "manifest.json")
    path = ROOT / "data.npz"
    req(sha(path.read_bytes()) == m["fixture_sha256"], "Archive data checksum mismatch")
    with np.load(path, allow_pickle=False) as n:
        values = dict(n)
    req(len(values) == 4 * len(m["records"]), "Unexpected arrays in fixture")
    code = mount_verified_upstream()
    if args.keep_layout:
        d = args.keep_layout.resolve()
        out = audit(d, values, m, code, d / "official_data_only_config.json")
    else:
        with TemporaryDirectory(prefix="inkrelay-field-proof-") as t:
            out = audit(Path(t) / "data", values, m, code)
    doc = json.dumps(out, indent=2) + "\n"
    if args.out:
        with args.out.open("x") as f:
            f.write(doc)
    print(doc, end="")
