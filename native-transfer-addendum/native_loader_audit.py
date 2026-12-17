"""Replay the specimen-held-out pack through the December official C++ reader.

The original InkRelay pack and comparison's private scripts remain untouched.
"""

import argparse
import hashlib
import importlib.machinery as machinery
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

import numpy as np

PIN = "3f7e0de539003b2391d99851cb9a84391cb2dbb9"


def mount(r):
    got = subprocess.check_output(
        ["git", "-C", str(r), "rev-parse", "HEAD"], text=True
    ).strip()
    if got != PIN:
        raise RuntimeError("Wrong official pin")
    src = (r / "vesuvius/src/vesuvius").resolve()
    n = "vesuvius"
    if n in sys.modules:
        raise RuntimeError("vesuvius already imported")
    m = ModuleType(n)
    m.__path__ = [str(src)]
    m.__package__ = n
    m.__spec__ = machinery.ModuleSpec(n, loader=None, is_package=True)
    m.__spec__.submodule_search_locations = m.__path__
    sys.modules[n] = m
    return src


def compute(pack, upstream):
    import vc_reader._reader as native
    import vc_reader._transforms as transforms

    src = mount(upstream)
    sys.path.insert(0, str(pack))
    from vesuvius.ink_detection.volume_io import open_node

    import audit_holdout as checker

    assert open_node.__module__.startswith("vc_reader.reader"), open_node.__module__
    ext = [Path(x.__file__) for x in (native, transforms)]
    assert all(p.suffix == ".so" for p in ext)
    hashes = {x.name: hashlib.sha256(x.read_bytes()).hexdigest() for x in ext}

    doc = checker.read(pack / "manifest.json")
    assert checker.sha((pack / "data.npz").read_bytes()) == doc["fixture_sha256"]
    with np.load(pack / "data.npz", allow_pickle=False) as ds:
        data = dict(ds)
    checker.PIN = PIN
    with TemporaryDirectory(prefix="inkrelay-native-") as p:
        res = checker.audit(Path(p) / "zarr", data, doc, src)
    old = checker.read(pack / "test-results.json")
    assert res["official_data_splits"] == old["official_data_splits"]
    assert res["official_isolation"] == old["official_isolation"]
    res.update(
        native_backend=open_node.__module__,
        native_extensions_sha256=hashes,
        decoded_counts_match_older_python_reader=True,
        real_local_native=True,
    )
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-pack", type=Path, required=True)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    res = compute(a.dataset_pack.resolve(), a.upstream.resolve())
    s = json.dumps(res, indent=2) + "\n"
    with a.out.open("x") as f:
        f.write(s)
    print(s, end="")
