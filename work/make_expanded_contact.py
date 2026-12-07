from PIL import Image, ImageDraw
from pathlib import Path
p=Path(r"C:\Users\hacks\Documents\Codex\2026-11-26\how-x20\work\height_report_figures")
files=sorted(p.glob("expanded-*.png"),key=lambda x:int(x.stem.split("-")[1]))
out=Image.new("RGB",(4*220,5*320),"#d7d7d7")
d=ImageDraw.Draw(out)
for i,f in enumerate(files):
    im=Image.open(f).convert("RGB"); im.thumbnail((210,295))
    x=(i%4)*220+5; y=(i//4)*320+5
    out.paste(im,(x,y+16)); d.text((x,y),f.stem,fill="black")
out.save(p/"expanded_contact.png")
