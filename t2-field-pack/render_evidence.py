"""Render a directly reproducible evidence figure from CT and label arrays."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parent
C = {
    "bg": "#F7F7F0",
    "text": "#173244",
    "muted": "#476272",
    "rule": "#CED9D6",
    "hilite": "#00786D",
    "pos": (21, 191, 153),
    "neg": (69, 130, 174),
    "vonly": (250, 181, 70),
    "delta": (255, 96, 124),
}


def txt(d, x, y, s, size=18, color="text", bold=False):
    n = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        f = ImageFont.truetype(n, size)
    except OSError:
        f = ImageFont.load_default(size=size)
    d.text((x, y), s, fill=C.get(color, color), font=f)


def png(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).resize(
        (186, 186), Image.Resampling.NEAREST
    )


def tint(bg, labels):
    z = np.repeat(bg[..., None], 3, axis=-1)
    for mask, c, opacity in labels:
        z[mask] = (1 - opacity) * z[mask] + np.asarray(C[c], float) * opacity
    return z


def main():
    m = json.loads((BASE / "manifest.json").read_bytes())
    r = json.loads((BASE / "label-disagreement.json").read_bytes())
    b = json.loads((BASE / "alternatives.json").read_bytes())
    for p, sha in [
        ("data.npz", m["fixture_sha256"]),
        ("alternatives.npz", b["sha256"]),
    ]:
        assert hashlib.sha256((BASE / p).read_bytes()).hexdigest() == sha
    g = Image.new("RGB", (1440, 1154), C["bg"])
    d = ImageDraw.Draw(g)
    d.rectangle((42, 29, 55, 42), fill=C["hilite"])
    txt(d, 66, 24, "INKRELAY    /    T2 FIELD PACK", 23, bold=True)
    txt(d, 42, 79, "One CT crop, three mask-placement choices", 40, bold=True)
    txt(
        d,
        42,
        141,
        "Native T2 · 24 training patches + 15 from a physically separate scroll · all loaded on CPU",
        22,
        color="muted",
    )
    d.line((42, 189, 1398, 189), fill=C["rule"], width=2)
    groups = {q["id"]: q for q in m["records"]}
    flagged = max(
        (q for q in r["patches"] if q["side"] == "validation"),
        key=lambda x: x["validation_outside_supervision_nonink"],
    )
    which = ["0009b_3_t2_00", "1667_7_t2_00", "0841_2_t2_00", flagged["id"]]
    if len(set(which)) < 4:
        which[2] = "0841_1_t2_00"
    xp = [340, 560, 780, 1000]
    for x, h in zip(
        xp,
        [
            "CT center layer",
            "InkRelay supervision",
            "Resize disagreement",
            "Affine disagreement",
        ],
        strict=True,
    ):
        txt(d, x, 208, h, 17, bold=True)
    with (
        np.load(BASE / "data.npz", allow_pickle=False) as ds,
        np.load(BASE / "alternatives.npz", allow_pickle=False) as alt,
    ):
        for ix, ident in enumerate(which):
            e = groups[ident]
            y = 251 + 211 * ix
            specimen = e["sample"].removeprefix("PHerc")
            side = e["side"]
            txt(d, 42, y + 7, "PHerc. " + specimen, 26, bold=True)
            txt(d, 42, y + 45, ident, 17, color="muted")
            txt(d, 42, y + 76, side.upper(), 16, color="hilite", bold=True)
            txt(
                d, 42, y + 105, "T2 tile " + str(tuple(e["tile_yx"])), 16, color="muted"
            )
            txt(
                d,
                42,
                y + 145,
                f"{e['active_positive']:,} positive · {e['active_negative']:,} negative",
                15,
                color="muted",
            )
            ct = ds[ident + "_ct"][8].astype(float)
            lo, hi = np.quantile(ct[ct > 0], [0.05, 0.95])
            bg = np.clip((ct - lo) * 195 / max(1, hi - lo) + 25, 0, 235)
            a, s, v = (
                ds[f"{ident}_{key}"] > 0
                for key in ("inklabels", "supervision", "validation")
            )
            active = s & ~v if side == "train" else s & v
            dt = tint(
                bg,
                [
                    (active & ~a, "neg", 0.42),
                    (active & a, "pos", 0.72),
                    (v & ~s, "vonly", 0.77),
                ],
            )
            images = [bg, dt]
            for name in ("resize", "affine"):
                q = alt[ident + "_" + name]
                li = q & 1 > 0
                ls = q & 2 > 0
                lv = q & 4 > 0
                other = ls & ~lv if side == "train" else ls & lv
                delta = (a ^ li) & active & other
                images.append(tint(bg, [(delta, "delta", 0.89)]))
            for x, a in zip(xp, images, strict=True):
                g.paste(png(a), (x, y))
    d.line((42, 1090, 1398, 1090), fill=C["rule"], width=2)
    txt(d, 42, 1109, "Ink", 16, "pos", True)
    txt(d, 114, 1109, "Supervised background", 16, "neg", True)
    txt(
        d,
        392,
        1109,
        "Inherited validation outside supervision (not used)",
        16,
        "vonly",
        True,
    )
    txt(d, 932, 1109, "Labels disagree (not error)", 16, "delta", True)
    g.save(BASE / "field-evidence.png", optimize=True)


if __name__ == "__main__":
    main()
