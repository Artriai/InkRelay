"""Fetch only the Debian .deb files checked against the signed index during the test."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.request import urlopen

BASE = "https://deb.debian.org/debian/"

def fetch(lock,out):
    d=json.loads(lock.read_bytes())
    if d["base"]!=BASE or len(d["packages"])!=21:
        raise ValueError("Unexpected pinned Debian dependency set")
    def get(entry):
        key=entry["Filename"]; ln=int(entry["Size"])
        if not key.startswith("pool/main/") or ".." in key.split("/") or not 0<ln<15_000_000:
            raise ValueError("Unexpected .deb reference")
        f=out/Path(key).name
        if f.exists():
            raise FileExistsError(f)
        with urlopen(BASE+key,timeout=45) as r:b=r.read(ln+1)
        if len(b)!=ln or hashlib.sha256(b).hexdigest()!=entry["SHA256"]:
            raise ValueError("Source .deb hash mismatch")
        with f.open("xb") as q:q.write(b)
        return f
    records=list(d["packages"].values())
    if sum(int(r["Size"]) for r in records)>25_000_000:
        raise ValueError("Package data cap")
    with ThreadPoolExecutor(4) as ex:
        files=list(ex.map(get,records))
    for f in files:
        # Never run package maintainers' install scripts or install into system paths.
        subprocess.run(["dpkg-deb","-x",str(f),str(out/"root")],check=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lock",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    fetch(a.lock,a.out)

