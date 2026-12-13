"""Redraw the original PixAI check images with Pillow."""
from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).parent
OUT.mkdir(exist_ok=True)

# A sailboat on a lake, landscape with black letterboxing after resize.
im = Image.new("RGB", (540, 320), "#c4e5fa")
d = ImageDraw.Draw(im)
d.ellipse((415, 25, 470, 80), fill="#ffd675")
d.polygon([(0, 168), (92, 65), (176, 165), (270, 93), (374, 170), (488, 126), (540, 164),
           (540, 203), (0, 203)], fill="#667c92")
d.rectangle((0, 175, 540, 320), fill="#468dab")
d.polygon([(205, 229), (291, 229), (275, 246), (221, 246)], fill="#9d4936")
d.line((248, 150, 248, 229), fill="#392e31", width=4)
d.polygon([(244, 155), (212, 223), (244, 223)], fill="#fff6d9")
d.polygon([(252, 164), (252, 223), (282, 223)], fill="#efbd62")
im.save(OUT / "sailboat.png")

# An orange cat drawn as a sticker. Preserve transparency in the fixture.
im = Image.new("RGBA", (320, 320))
d = ImageDraw.Draw(im)
d.polygon([(59, 143), (59, 48), (128, 94), (198, 92), (262, 45), (260, 152)], fill="#cf803d")
d.ellipse((44, 81, 277, 262), fill="#e69b53", outline="#774530", width=4)
for x in (110, 210):
    d.ellipse((x-10, 151, x+9, 174), fill="#352d31")
    d.ellipse((x-5, 153, x, 159), fill="white")
d.polygon([(147, 185), (173, 185), (160, 199)], fill="#a25751")
for y in (185, 202):
    d.line((32, y-8, 104, y+2), fill="#774530", width=3)
    d.line((218, y+2, 289, y-8), fill="#774530", width=3)
im.save(OUT / "cat.png")

im = Image.new("RGB", (267, 421), "#253351")
d = ImageDraw.Draw(im)
d.ellipse((108, 55, 205, 152), fill="#ffe4ac")
d.ellipse((135, 37, 219, 130), fill="#253351")
for x,y in ((21,54), (74,115), (217,184), (120,206), (55,172), (244,57), (144,27)):
    d.polygon([(x,y-5),(x+2,y-1),(x+6,y),(x+2,y+2),(x,y+6),(x-2,y+2),(x-6,y),(x-2,y-1)],fill="white")
for x,y,h in ((0,245,180), (65,307,120), (106,276,148), (192,232,192), (244,301,130)):
    d.polygon([(x-48,y+h),(x,y),(x+48,y+h)],fill="#10282e")
im.save(OUT / "night.png")

im = Image.new("RGB", (378, 284), "#f8ead3")
d = ImageDraw.Draw(im)
d.ellipse((90,206,308,243), fill="#b99a8d")
d.ellipse((226,115,300,191), outline="#96543f", width=14)
d.rounded_rectangle((105,112,253,221),radius=25,fill="#c87b59")
d.ellipse((105,99,253,130),fill="#f3be91")
d.ellipse((112,104,246,125),fill="#58392b")
for x in (142, 171, 201):
    d.arc((x,49,x+15,94), 75, 280, fill="#c9b7a6", width=3)
im.save(OUT / "cup.png")
