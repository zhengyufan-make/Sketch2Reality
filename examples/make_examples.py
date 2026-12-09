"""Small hand-authored geometry and example color card, not model outputs."""
from pathlib import Path
from PIL import Image, ImageDraw

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    im = Image.new("RGB",(512,512),"white")
    d = ImageDraw.Draw(im)
    def line(*p, w=4):
        d.line(p, fill="#202020", width=w, joint="curve")
    line((69,257),(154,160),(212,103),(350,235),(335,240),(212,122),(82,262),(69,257))
    line((212,103),(342,126),(439,224),(350,235))
    line((84,261),(84,375),(335,389),(335,240))
    line((335,389),(427,354),(427,226))
    line((184,380),(184,285),(234,289),(234,383))
    d.ellipse((221,335,226,340),fill="#202020")
    line((106,282),(155,284),(155,328),(106,326),(106,282),w=3)
    line((131,283),(131,327),w=2); line((106,303),(155,306),w=2)
    line((257,291),(308,294),(308,338),(257,335),(257,291),w=3)
    line((282,293),(282,337),w=2); line((257,314),(308,316),w=2)
    line((357,273),(395,265),(395,305),(357,315),(357,273),w=3)
    line((296,115),(296,75),(318,79),(318,122),w=4)
    line((55,377),(86,375)); line((425,354),(456,353),w=3)
    im.save(root / "cottage.png")
    # A compact night palette, arranged by brightness; not an external photo.
    colors = ["#192339","#344861","#526d87","#879db0","#bbcbd4","#e9e4d9"]
    pal = Image.new("RGB",(360,240))
    d = ImageDraw.Draw(pal)
    for i, color in enumerate(colors):
        d.rectangle((i*60,0,(i+1)*60-1,239),fill=color)
    pal.save(root / "blue-hour.png")
