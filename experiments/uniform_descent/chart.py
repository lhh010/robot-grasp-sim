"""Build a static comparison chart from both paired holdout summaries."""
import json
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent
PANELS = [
    ("descent_timing", "alpha.49", "相同耗时下，等待能代替减速吗？",
     [("early","原速"),("dwell","原速后停留"),("tail","后半程半速"),("early_slow","全程半速")]),
    ("uniform_descent", "alpha.51", "全程均匀减速，能否缩短周期？",
     [("early","原速"),("uniform863","均匀 863 步"),("uniform1007","均匀 1007 步"),("early_slow","全程半速")]),
]


def render():
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="652" viewBox="0 0 1040 652" role="img">',
           '<title>SO-101 提前加力后的放置速度对照</title>',
           '<rect width="1040" height="652" rx="16" fill="#f4f7fa"/>',
           '<g font-family="Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif">']
    def text(x,y,value,size=18,color="#183346",weight=400,anchor="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>')
    text(32,44,"SO-101     放置速度与严格成功",28,weight=700)
    text(32,76,"每轮按相同初态配对比较，两轮种子不同。所有路线均从抬升开始使用 0.85 N 档。",17,"#476177")
    for i,(folder,version,title,modes) in enumerate(PANELS):
        d = json.loads((ROOT.parent/folder/"holdout/summary.json").read_bytes())["total"]
        y = 98 + i*253
        n = d["paired"]
        out.append(f'<rect x="22" y="{y}" width="996" height="240" rx="12" fill="white"/>')
        text(42,y+31,version,18,"#086c6b",700)
        text(155,y+31,title,20,weight=700)
        for x,label,anchor in [(42,"放置方式","start"),(229,f"严格成功（共 {n} 个初态）","start"),
                               (726,"碰撞","end"),(838,"高载","end"),(990,"平均用时","end")]:
            text(x,y+66,label,16,"#476177",anchor=anchor)
        for j,(mode,name) in enumerate(modes):
            row = d["totals"][mode]
            v = y+98+39*j
            text(42,v,name)
            for width,fill in ((342,"#eaf0f4"),(342*row["strict"]/n,
                          "#11817b" if mode=="early_slow" else "#537bad")):
                out.append(f'<rect x="229" y="{v-15}" width="{width:.2f}" height="17" rx="4" fill="{fill}"/>')
            text(621,v,row["strict"],19,weight=700,anchor="end")
            for x,k in ((726,"collision"),(838,"high")):
                text(x,v,row[k],18,"#ab411e" if row[k] else "#526b7b",anchor="end")
            text(990,v,f"{row['seconds']/n:.3f} s",18,anchor="end")
    text(32,631,"严格成功要求任务成功、无碰撞且单指接触力峰值不超过 10 N。平均用时为完整仿真周期。",16,"#476177")
    return "\n".join(out+["</g></svg>",""])


if __name__=="__main__":
    (ROOT/"timing.svg").write_text(render(),encoding="utf8",newline="\n")
