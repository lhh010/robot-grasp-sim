"""Render a tactile classification timeline from the archived replay."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def render():
    results = json.loads((ROOT/"holdout/summary.json").read_bytes())["results"]
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="450" viewBox="0 0 1000 450" role="img">',
           '<title>SO-101 触觉辨识时机与轻重误判</title>',
           '<rect width="1000" height="450" fill="#f4f7fa" rx="16"/>',
           '<g font-family="Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif">']
    def label(x, y, text, size=18, color="#15394b", weight=400):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}">{text}</text>')
    label(32, 46, "SO-101    何时能从触觉分辨 135 g 与 155 g？", 28, weight=700)
    label(32, 82, "固定 0.95 N 轨迹，120 个初态。每次预测排除相同几何和相同种子的所有训练记录。")
    colors = ["#077770", "#bf4e28", "#74869d"]
    for i, name in enumerate(["正确", "重判轻", "轻判重"]):
        label(650+110*i, 134, name, 18, colors[i], 700)
    for i, key in enumerate(["0", "100", "200", "400"]):
        y = 154+57*i
        label(32, y+23, "闭合末" if i==0 else f"+{key} ms", weight=600)
        x = 145
        row = results["actual_tactile"][key]
        for j, k in enumerate(("correct", "heavy_as_light", "light_as_heavy")):
            count = row[k]
            out.append(f'<rect x="{x}" y="{y}" width="{4*count}" height="32" fill="{colors[j]}"/>')
            x += 4*count
            label(657+110*j, y+24, count, 20, colors[j], 600)
        if x != 625:
            raise ValueError("missing records")
    label(32, 419, "按原噪声与延迟重放双指力和开度。只测质量分类，未执行中途降档。", 17)
    return "\n".join(out+["</g></svg>", ""])


if __name__ == "__main__":
    (ROOT/"timing.svg").write_text(render(), encoding="utf8", newline="\n")
