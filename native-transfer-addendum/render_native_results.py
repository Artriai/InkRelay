"""Make a reproducible side-by-side tile-plan illustration from the measured results."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W,H=1480,646
FONTS=Path("/usr/share/fonts/truetype/dejavu")


def draw_report(spec, out):
    records=spec["records"]
    assert 1 <= len(records) <= 3
    canv=Image.new("RGB",(W,H),"#f6f8fa")
    d=ImageDraw.Draw(canv)
    def txt(x,y,s,size,color="#101828",bold=False):
        f=ImageFont.truetype(str(FONTS / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")),size)
        d.text((x,y),s,fill=color,font=f)
    txt(32,27,"Skip empty label tiles. Keep every label.",38,bold=True)
    txt(33,86,"InkRelay · official December CPU rasterizer · full open-data T2 targets",21,"#475569")
    dark,light,outline="#087d72","#e7eef3","#cdd9e3"
    n=0; total=0; pixels=0
    width=452
    for j,r in enumerate(records):
        start=35+j*481
        d.rounded_rectangle((start,139,start+width,500),radius=13,fill="white",outline="#d1dce8")
        txt(start+17,158,f'{r["sample"]} · {r["key"]}',22,bold=True)
        h,w=r["new_shape"]
        rows,cols=(h+511)//512,(w+511)//512
        ss=set(tuple(x) for x in r["candidate_tile_coordinates"])
        assert len(ss)==r["retained_tiles"] and rows*cols==r["total_tiles"]
        size=max(2,min(9,170//cols,169//rows))
        txt(start+22,205,"Exhaustive",17,"#475569",True)
        txt(start+249,205,"Zero-safe sparse",17,"#475569",True)
        for yy in range(rows):
            for xx in range(cols):
                for shift,col in ((22,dark),(249,dark if (yy,xx) in ss else light)):
                    x=start+shift+xx*size;y=239+yy*size
                    d.rectangle((x,y,x+size-1,y+size-1),fill=col,outline=outline)
        kept,full=len(ss),rows*cols
        n+=kept;total+=full;pixels+=r["total_pixels"]
        txt(start+22,426,f"{full-kept:,}/{full:,} tiles proved zero",21,"#087d72",True)
        txt(start+22,462,f'{len(r["export"]["planes"])} label planes · exact full-canvas match',16,"#475569")
    d.rectangle((37,529,53,545),fill=dark)
    txt(63,524,"Rasterized",17,"#334155")
    d.rectangle((190,529,206,545),fill=light,outline=outline)
    txt(216,524,"Not rasterized; label bytes proven zero",17,"#334155")
    txt(37,570,f"{pixels:,} output pixels compared · {total-n:,}/{total:,} tiles skipped · no image training",20,bold=True)
    txt(37,609,"Tests are for label planes only, without seam filling. Geometric validity/distance is not exported.",16,"#475569")
    canv.save(out,optimize=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    draw_report(json.loads(a.report.read_bytes()),a.out)
