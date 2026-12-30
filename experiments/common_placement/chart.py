"""Render the frozen cohort summary without graphical dependencies."""
import json
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent
LABELS = {
    "stock": "原控制", "early": "提前加力", "dwell": "末端等时", "tail": "后段半速",
    "uniform863": "均匀863", "uniform1007": "均匀1007",
    "early_slow": "全程半速", "guard": "半速保护",
}


def render(summary):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="658" role="img" viewBox="0 0 1100 658">',
             '<title>SO-101 八路放置对照，各配置的严格成功次数</title>',
             '<rect width="1100" height="658" fill="#f4f7fa" rx="16"/>',
             '<g font-family="Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif">']

    def label(x, y, value, size=18, color="#143348", weight=400, anchor="middle"):
        parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}" font-weight="{weight}">{escape(str(value))}</text>')

    label(30, 45, "SO-101    八种放置控制的严格成功次数", 28, weight=700, anchor="start")
    label(30, 80, "每个格子最多 12 次，颜色越深表示成功次数越多。各列复用相同初态，报警计作失败。", anchor="start")
    label(30, 128, "物品    mm  /  g", anchor="start")
    for j, title in enumerate(LABELS.values()):
        label(275 + 105*j, 128, title, weight=600)
    for i, (key, group) in enumerate(sorted(summary["groups"].items())):
        shape, dims, mass = key.split("_")
        name = {"box": "方盒", "cylinder": "圆柱"}[shape]
        y = 145 + i*45
        label(30, y+27, f"{name}   {dims.replace('x','×')}  /  {mass}", anchor="start")
        if group["paired"] != 12:
            raise ValueError("Chart requires full groups")
        for j, mode in enumerate(LABELS):
            n = group["totals"][mode]["strict"]
            x = 275 + j*105
            color = ("#e4eaf0", "#b8dedb", "#76c4bc", "#308783", "#075752")[(n+2)//3]
            parts.append(f'<rect x="{x-50}" y="{y}" width="100" height="40" rx="5" fill="{color}"/>')
            label(x, y+27, n, 20, "#ffffff" if n>6 else "#143348", 600)
    for i, (title, metric) in enumerate([("严格成功 / 96", "strict"), ("碰撞", "collision"), ("未释放", "released")]):
        y = 545 + i*39
        label(30, y, title, weight=600, anchor="start")
        for j, mode in enumerate(LABELS):
            n = summary["total"]["totals"][mode][metric]
            label(275+105*j, y, 96-n if metric=="released" else n, 19, weight=600)
    return "\n".join(parts+["</g></svg>",""])


if __name__ == "__main__":
    data = json.loads((ROOT/"holdout/summary.json").read_bytes())
    (ROOT/"comparison.svg").write_text(render(data), encoding="utf8", newline="\n")
