from PIL import Image, ImageDraw
from pathlib import Path
p=Path(r"C:\Users\hacks\Documents\Codex\2026-11-26\how-x20\work\height_report_figures")
files=sorted(p.glob("page-*.png"), key=lambda x:int(x.stem.split("-")[1]))
out=Image.new("RGB",(936,1320),"#d8dde0")
d=ImageDraw.Draw(out)
for i,f in enumerate(files):
    im=Image.open(f).convert("RGB")
    im.thumbnail((300,420))
    x=(i%3)*312+6; y=(i//3)*440+6
    out.paste(im,(x,y+18))
    d.text((x,y),f.name,fill="black")
out.save(p/"contact.png")
