"""Create data figures from measurement arrays, not generated letters or painted ink."""

import argparse
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

from ctcheck import evaluate
from inkcheck import B
from relay import Masks, read


def font(sz, bold=False):
    opts = [
        "/usr/share/fonts/truetype/artifacts/inter/Inter_"
        + ("700Bold" if bold else "400Regular")
        + ".ttf",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    ]
    for f in opts:
        try:
            return ImageFont.truetype(f, sz)
        except OSError:
            pass
    return ImageFont.load_default(size=sz)


def read_old(k, d, folder):
    ma = Masks(d, folder)
    shape = tuple((ma.shape + 7) // 8)
    mask = np.zeros(shape, np.uint8)
    for ij in ma.keys:
        tile = ma.tile(*ij)[4::8, 4::8]
        j, i = np.array(ij) * 64
        crop = mask[j : j + 64, i : i + 64]
        crop[:] = tile[: crop.shape[0], : crop.shape[1]]
    return mask


def read_new(k, d):
    new = np.array(read(Path("data") / k / "relay.json")["target_shape_yx"])
    out = np.zeros(tuple((new + 7) // 8), np.uint8)
    for bit, name in enumerate(["inklabels", "supervision"]):
        for fn in sorted((Path("data") / k / (name + ".zarr/0")).glob("[0-9]*/[0-9]*")):
            j, i = int(fn.parent.name) * 64, int(fn.name) * 64
            tile = np.frombuffer(zlib.decompress(fn.read_bytes()), np.uint8).reshape(
                B, B
            )[4::8, 4::8]
            crop = out[j : j + 64, i : i + 64]
            crop[:] |= tile[: crop.shape[0], : crop.shape[1]] & (1 << bit)
    return out


def overlay(img, mask):
    base = np.array([17, 31, 46], float) + (img[..., None] / 255.0) * np.array(
        [222, 218, 184]
    )
    ink = mask == 3
    edge = ndi.binary_dilation(ink, iterations=1) & ~ndi.binary_erosion(
        ink, iterations=1
    )
    base[edge] = base[edge] * 0.15 + np.array([253.0, 147.0, 62.0]) * 0.85
    return Image.fromarray(base.clip(0, 255).astype("u1"))


def overview(folder, k="1667_7"):
    d = read("catalog.json")[k]
    old = read_old(k, d, folder)
    new = read_new(k, d)
    with Image.open(Path(folder) / d["ink_t2"]) as im:
        ref = np.asarray(im.convert("L"))
    hh, ww = 288, 672
    # Choose a densely annotated example using ONLY the transported supervision+ink mask.
    # No CT score or prediction intensity participates in selecting the crop.
    sub = (new[::8, ::8] == 3).astype("f")
    score = ndi.uniform_filter(sub, size=(hh // 8, ww // 8), mode="constant")
    aux = score.copy()
    aux[: hh // 16 + 1] = 0
    aux[-hh // 16 - 1 :] = 0
    aux[:, : ww // 16 + 1] = 0
    aux[:, -ww // 16 - 1 :] = 0
    y, x = np.array(np.unravel_index(aux.argmax(), aux.shape)) * 8 - [hh // 2, ww // 2]
    print(k, y, x)
    data = ref[y : y + hh, x : x + ww]
    Y, X = np.mgrid[y : y + hh, x : x + ww]
    resized = ndi.map_coordinates(
        old,
        [
            (Y + 0.5) * old.shape[0] / new.shape[0] - 0.5,
            (X + 0.5) * old.shape[1] / new.shape[1] - 0.5,
        ],
        order=0,
    )
    identical = ndi.map_coordinates(old, [Y, X], order=0)
    ours = new[y : y + hh, x : x + ww]
    # Publish just a small derived excerpt, not a dump of the full model preview.
    np.savez_compressed(
        "evidence/overlay.npz",
        key=k,
        old=identical,
        resized=resized,
        relay=ours,
        preview=data,
        origin=np.array([y, x]),
    )


def demo():
    a = np.load("evidence/overlay.npz", allow_pickle=False)
    panels = [
        ("T2 model preview", np.zeros_like(a["old"])),
        ("Unchanged pixel coordinates", a["old"]),
        ("Resize to canvas", a["resized"]),
        ("InkRelay", a["relay"]),
    ]
    canvas = Image.new("RGB", (1404, 744), "#f4f4ef")
    draw = ImageDraw.Draw(canvas)
    for i, (label, mask) in enumerate(panels):
        x = 20 + (i % 2) * 692
        y = 16 + (i // 2) * 338
        draw.text((x, y), label, font=font(22, True), fill="#17304b")
        canvas.paste(overlay(a["preview"], mask), (x, y + 36))
    draw.text(
        (20, 702),
        "PHerc. 1667     /     Orange: supervised label boundaries. Light: existing T2 model predictions, not observed ink.",
        font=font(19),
        fill="#405366",
    )
    canvas.save("evidence/overlay.png")


def window(row):
    p = Path("evidence/windows") / (row["key"] + "-" + str(row["index"]) + ".npz")
    with np.load(p, allow_pickle=False) as obj:
        raw = dict(obj)
    _, imgs = evaluate(**raw, return_images=True)
    # Use the average of the central 20% of each signed high-pass CT slab, not ink scores.
    half = max(1, len(imgs["t2"]) // 10)
    mid = len(imgs["t2"]) // 2
    panels = {k: v[mid - half : mid + half + 1].mean(axis=0) for k, v in imgs.items()}
    lim = np.percentile(np.abs(np.stack(list(panels.values()))), 98.5)
    return {
        k: Image.fromarray(
            np.uint8(np.clip(128 + 118 * v / max(lim, 1e-6), 0, 255))
        ).convert("RGB")
        for k, v in panels.items()
    }


def select(rows):
    # Median-like example per sample, including 0139's comparison loss separately.
    out = []
    for scroll in ("0009B", "0139", "0500P2", "0841", "1667"):
        subset = [r for r in rows if r["key"].split("_")[0] == scroll]
        mid = np.median([r["relay"] for r in subset])
        out.append(min(subset, key=lambda z: abs(z["relay"] - mid)))
    out.append(max(rows, key=lambda z: z["affine"] - z["relay"]))
    return out


def gallery():
    rows = read("evidence/ct.json")
    picks = select(rows)
    canvas = Image.new("RGB", (1192, 1500), "#f4f4ef")
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (30, 20),
        "Does the same patch of papyrus line up?",
        font=font(35, True),
        fill="#17304b",
    )
    draw.text(
        (30, 73),
        "CT texture from the old render compared with the re-registered T2 render. Higher correlation is better.",
        font=font(21),
        fill="#405366",
    )
    for i, key in enumerate(("Resize", "Affine", "InkRelay", "T2 reference")):
        draw.text(
            (330 + 210 * i, 119),
            key,
            font=font(22, True),
            fill=("#057666" if i == 2 else "#17304b"),
        )
    for i, r in enumerate(picks):
        im = window(r)
        y = 163 + i * 209
        draw.text(
            (30, y + 44),
            "PHerc. " + r["key"].split("_")[0],
            font=font(23, True),
            fill="#17304b",
        )
        draw.text(
            (30, y + 82),
            r["key"] + " / " + str(r["index"]),
            font=font(20),
            fill="#405366",
        )
        if i == 5:
            draw.text(
                (30, y + 114),
                "Largest loss to affine",
                font=font(18, True),
                fill="#994c2b",
            )
        for j, key in enumerate(("resize", "affine", "relay", "t2")):
            x = 330 + 210 * j
            canvas.paste(im[key].resize((168, 168), Image.Resampling.NEAREST), (x, y))
            if j < 3:
                draw.text(
                    (x + 43, y + 172),
                    f"{r[key]:.3f}",
                    font=font(19, True),
                    fill=("#057666" if j == 2 else "#17304b"),
                )
    draw.text(
        (30, 1438),
        "First five rows: window nearest each sample’s median InkRelay score. Last row: worst relative loss.",
        font=font(19),
        fill="#405366",
    )
    draw.text(
        (30, 1465),
        "Images: central band of filtered CT. Scores: full common slab, separate best depth lag for each method.",
        font=font(19),
        fill="#405366",
    )
    canvas.save("evidence/ct-gallery.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path)
    arg = p.parse_args()
    if arg.cache is not None:
        overview(arg.cache)
    demo()
    gallery()
