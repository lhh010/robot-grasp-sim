"""Plot an actual paired development trace without rerunning dynamics."""
import argparse
import json
import lzma
from pathlib import Path

from robot_grasp.so101 import load_relief as r


def figure(row):
    r.verify(row)
    stock,relief = row["runs"]
    anchor = relief["relief"]["command"]["step"]
    end = relief["intervention"]["planned"]["release"]
    split,shape,w,h,seed,mass = row["args"]
    left,right = 112,974
    start = anchor-50
    def x(n):
        return left+(n-start)*(right-left)/(end-start)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="600" viewBox="0 0 1040 600" font-family="Segoe UI,Microsoft YaHei,sans-serif" font-size="17" fill="#17334f">',
           '<rect width="1040" height="600" rx="18" fill="#f7fafc"/>',
           '<text x="36" y="45" font-size="25" font-weight="bold">卸载前后的桌面载荷与夹爪开度</text>',
           f'<text x="36" y="78">{split} / {shape}　{w} × {h} mm　{mass} g　seed {seed}</text>']
    colors = ("#9d4f19","#007c78")
    for color,txt,at in zip(colors,("原控制","微量卸载"),(665,819)):
        svg.append(f'<path d="M{at} 53h38" stroke="{color}" stroke-width="4"/><text x="{at+50}" y="59">{txt}</text>')
    for top,field,label in ((139,6,"桌载 (N)"),(364,5,"开度 (mm)")):
        values = [[(p[0],p[field]) for p in run["telemetry"]["trace"] if start<=p[0]<=end]
                  for run in (stock,relief)]
        if [t for t,_ in values[0]]!=[t for t,_ in values[1]]:
            raise ValueError("not aligned")
        ymax = 4*max(1,int(max(v for series in values for _,v in series)/4)+1)
        def y(v):
            return top+158-158*v/ymax
        svg.append(f'<text x="19" y="{top-19}">{label}</text>')
        for i in range(5):
            level = ymax*i//4
            svg.append(f'<path d="M{left} {y(level)}H{right}" stroke="#d1dde6"/><text text-anchor="end" x="91" y="{y(level)+5}">{level}</text>')
        svg.append(f'<rect x="{x(anchor)}" y="{top}" width="{x(anchor+r.LENGTH)-x(anchor)}" height="158" fill="#007c78" opacity=".10"/>')
        for color,series in zip(colors,values):
            coords = " ".join(f"{x(n):.2f},{y(v):.2f}" for n,v in series)
            svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="3.2" stroke-linejoin="round"/>')
    svg.append(f'<text x="{x(anchor)}" y="122" fill="#007c78">上抬指令 160 ms</text>')
    for ms in range(-100,2*(end-anchor)+1,100):
        svg.append(f'<text x="{x(anchor+ms/2)}" y="550" text-anchor="middle">{ms}</text>')
    svg.append('<text x="535" y="584" text-anchor="middle">相对卸载首条指令的时间 (ms)　·　每 20 ms 采样</text></svg>')
    return "\n".join(svg)+"\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    shard = Path("experiments/load_relief/dev/box/1-00.json.xz")
    rows = json.loads(lzma.decompress(shard.read_bytes()))
    case, = [row for row in rows if row["args"]==["dev","box",51,50,6311000,145]]
    args.out.write_text(figure(case),encoding="utf8",newline="\n")


if __name__=="__main__":
    main()
