"""Plot paired group means from an archived online-relief summary (stdlib only)."""
import json
from pathlib import Path


def plot(data):
    rows = sorted(data["groups"].items(), key=lambda kv:int(kv[0].split("_")[-1]))
    z = data["totals"]
    h = len(rows)*43+218
    pieces = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 {h}" width="900" height="{h}" role="img">',
              '<title>SO-101 双指法向冲量相对固定档的变化</title>',
              '<desc>按质量与形状分组，只比较两个方案均严格成功的配对样本。负值表示冲量降低。</desc>',
              f'<rect width="900" height="{h}" rx="16" fill="#f6f8fb"/>',
              '<g font-family="system-ui, Microsoft YaHei, sans-serif" fill="#172d46">']

    def label(x,y,s,size=15,weight=400,color="#172d46",anchor="start"):
        pieces.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                      f'text-anchor="{anchor}" fill="{color}">{s}</text>')

    def line(x1,y1,x2,y2,color="#d7e1ec"):
        pieces.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{color}" stroke-width="1.2"/>')

    label(30,44,"SO-101   /   抬升途中降低夹持力",24,700)
    label(30,77,f'双指法向冲量相对固定档变化    ·    共同严格成功 {z["common"]} 对    ·    平均 {z["delta"]:+.2f}%',17)
    label(30,116,"物体和尺寸 (mm)",14,600)
    label(225,116,"质量",14,600)
    label(332,116,"降力次数",14,600)
    label(866,116,"变化",14,600,anchor="end")
    line(30,130,870,130)
    scale = max(5,max(abs(v["delta"]) for _,v in rows)+.1)
    for i,(k,v) in enumerate(rows):
        shape,w,height,mass = k.split("_")
        y = 157+i*43
        label(30,y,("方盒 " if shape=="box" else "圆柱 Ø")+w+" × "+height)
        label(225,y,mass+" g")
        label(332,y,f'{v["light_steps"]+v["heavy_steps"]} / {v["n"]}')
        change = v["delta"]
        width = abs(change)*298/scale
        x = 718-width if change<0 else 718
        color = "#007568" if change<=0 else "#af4212"
        if width>.01:
            pieces.append(f'<rect x="{x:.3f}" y="{y-16}" width="{width:.3f}" height="21" rx="3" fill="{color}"/>')
        label(866,y,f"{change:+.2f}%" if abs(change)>=.005 else "0.00%",16,600,color,"end")
        if i==len(rows)//2-1:
            line(30,y+18,870,y+18)
    line(718,132,718,h-92,"#567187")
    label(718,h-70,"0%",13,500,anchor="middle")
    label(30,h-31,"负值表示冲量降低。仿真限定在已标定宽区和刚性单物体，默认控制器维持原设置。",14)
    return "\n".join(pieces+["</g></svg>",""])


if __name__=="__main__":
    root = Path(__file__).resolve().parent
    data = json.loads((root/"holdout/summary.json").read_bytes())
    (root/"paired.svg").write_text(plot(data),encoding="utf8",newline="\n")
