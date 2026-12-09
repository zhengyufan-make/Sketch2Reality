"""Built-in reference color cards; not object-specific colorization."""
from PIL import Image, ImageDraw

PALETTES = {
    "月夜冷蓝": ("#192339","#344861","#526d87","#879db0","#bbcbd4","#e9e4d9"),
    "日落暖金": ("#402a31","#865045","#be7851","#e3a65c","#f4ce89","#fff0cf"),
    "森林自然": ("#1d3029","#3b5140","#6c7853","#a1a77b","#c8c6a3","#e9e6d1"),
    "梦幻紫粉": ("#34293f","#604665","#907499","#bea1bd","#e0c7d6","#f5eaf0"),
    "电影青橙": ("#18333b","#295b63","#698c88","#c68d64","#ecbd91","#f8e5c9"),
    "黑白银灰": ("#202329","#494d53","#777b80","#a9acb0","#d5d7d8","#f2f2f0"),
    "清晨浅蓝": ("#42647a","#7198ac","#a4c3cf","#c9dce0","#e2efec","#fbfdf5"),
    "奶油蜜桃": ("#835b50","#bf8570","#e1ad94","#f2cfb8","#fae6cf","#fff6e6"),
    "樱花粉白": ("#875e70","#bc879c","#dcaabd","#efcfda","#f8e5e9","#fff8f7"),
    "薄荷浅绿": ("#406c62","#78a696","#a9cebc","#d2e9d9","#e6f4e8","#fbfff5"),
    "梦幻薰衣草": ("#65557d","#9484ad","#b9acce","#d9cfe7","#ebe5f4","#faf7ff"),
    "晴空湖蓝": ("#296177","#568ea5","#82b7c6","#b2d7dc","#daf0ec","#f5fcf6"),
    "暖阳香槟": ("#856840","#bc9659","#ddbd81","#f0d9ab","#f9eacd","#fff8e8"),
    "雪境冰晶": ("#5c707d","#8fa7b3","#bbced5","#d9e7e8","#edf6f2","#ffffff"),
    "玫瑰复古": ("#573c44","#89606b","#b3878b","#d4aca8","#ebd0c2","#f7eadc"),
    "热带珊瑚": ("#723f40","#b75e51","#df8b6e","#f3b59a","#fad9bd","#fff0d8"),
    "静谧海洋": ("#153b50","#266979","#4998a3","#87c7c4","#c4e5db","#edf7e8"),
    "金色秋叶": ("#4d3024","#85502e","#bd773d","#dda458","#efc887","#f9e7bf"),
}
CUSTOM = "自定义参考图"


def color_card(name):
    if name not in PALETTES:
        raise ValueError("请选择预设色卡。")
    im = Image.new("RGB",(360,240))
    draw = ImageDraw.Draw(im)
    for i, color in enumerate(PALETTES[name]):
        draw.rectangle((60*i,0,60*(i+1)-1,239),fill=color)
    return im
