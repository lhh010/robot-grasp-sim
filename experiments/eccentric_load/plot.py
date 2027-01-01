"""Rebuild the public summary graphic from paired holdout counts."""
import json
from pathlib import Path
from xml.etree import ElementTree as ET


def chart(groups):
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 900 335",
                     width="900", height="335", role="img")
    ET.SubElement(svg,"title").text = "重心位置与独立力矩复核的判轻结果"
    ET.SubElement(svg,"rect",width="900",height="335",rx="14",fill="#f5f7fb")
    group = ET.SubElement(svg,"g",{"font-family":"system-ui, Microsoft YaHei, sans-serif"})

    def label(x,y,text,size=16,color="#19334d"):
        ET.SubElement(group,"text",{"x":str(x),"y":str(y),"font-size":str(size),"fill":color}).text = text

    label(26,42,"偏心物品台架试验   /   独立力矩复核",24)
    label(26,79,"两组总重均为 163 g。每个重心位置分别测试 64 件轻物和 64 件重物。")
    label(26,122,"目标重心位置")
    label(238,122,"轻物正确判轻",17,"#037368")
    label(568,122,"重物误判为轻",17,"#b73a1e")
    for i,(key,name) in enumerate([("-4","远离邻物 4 mm"),("0","几何中心"),("4","靠近邻物 4 mm")]):
        y = 164+46*i
        label(26,y,name)
        g = groups[key]
        for x,metric,col in [(238,"light","#08766b"),(568,"heavy_as_light","#bd4024")]:
            value = g["moment"][metric]
            for width,fill in [(225,"#dfe6ef"),(225*value/(g["n"]/2),col)]:
                ET.SubElement(group,"rect",x=str(x),y=str(y-17),width=str(width),height="21",rx="3",fill=fill)
            label(x+236,y,f"{value}/64")
    label(26,308,"远离邻物时 128 次全部弃权。图中为离线判断，没有执行自动降力。",15)
    return ET.tostring(svg,encoding="unicode")+"\n"


if __name__=="__main__":
    root = Path(__file__).resolve().parent
    summary = json.loads((root/"holdout/summary.json").read_bytes())
    (root/"offset.svg").write_text(chart(summary["groups"]),encoding="utf8",newline="\n")
