"""Rebuild a development counterexample from the archived depth and contacts."""
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import scale_region as r

ROOT = Path(__file__).resolve().parent


def render():
    row = json.loads(lzma.decompress((ROOT / "dev/014.xz").read_bytes()))[1]
    case = r.evaluate(row)
    readings = case["stress"]
    i = r.OFFSETS[2].index((-2, 2))
    if not (readings["edge_2"][i] and readings["guard_2"][i] is None):
        raise ValueError("expected a boundary counterexample")
    gap = case["gaps_mm"]["2"][i]
    # The four coplanar supporting corners of this box, in the 800 ms solve.
    contacts = row["contacts"][399]
    xy = (np.array(contacts)[:, :2] - r.sensor.CENTER) * 1000
    outside = np.max(np.abs(xy), axis=1) > r.sensor.HALF_M * 1000
    if len(xy) != 4 or outside.sum() != 1:
        raise ValueError("expected one contact off the scale")
    points = 190 + xy * [4, -4]
    polygon = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    ink, muted, safe, risk = "#132e42", "#496173", "#007969", "#ba3c19"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 398" width="900" height="398" role="img">',
           '<title>155 g 方盒仅三个角落在称重区。配准偏差让无余量筛选误判。</title>',
           '<rect width="900" height="398" fill="#f7fafb"/>',
           '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">',
           f'<rect x="46" y="46" width="288" height="288" fill="#e4f4ef" stroke="{safe}" stroke-width="2"/>',
           f'<rect x="38" y="38" width="288" height="288" fill="none" stroke="{muted}" stroke-width="2" stroke-dasharray="6 5"/>',
           f'<polygon points="{polygon}" stroke="{ink}" stroke-width="1.5" fill="#cadce8" fill-opacity=".8"/>']
    for (x, y), missed in zip(points, outside):
        svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="7" fill="{risk if missed else safe}" stroke="white" stroke-width="2"/>')

    def text(x, y, value, size=17, color=ink, weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}">{value}</text>')

    text(54, 222, f'区外 {case["excluded_g"]:.2f} g', 16, risk, 700)
    text(44, 370, "实线  实际称重区", 15, safe)
    text(189, 370, "虚线  错位标定", 15, muted)
    text(390, 56, "一个角越界，重盒被判成轻物", 26, weight=700)
    text(390, 93, "开发样例   /   155 g 方盒   /   压力流   /   种子 9461002", 16, muted)
    for y, label, field, color in ((155, "全桌", "full", safe), (206, "局部", "local", risk)):
        value = readings[field]["estimate"]
        text(390, y, label)
        svg.append(f'<rect x="445" y="{y-18}" width="{value*2:.1f}" height="21" fill="{color}"/>')
        text(778, y, f"{value:.1f} g", 18, color, 700)
    svg.append(f'<path d="M727 118v105" stroke="{ink}" stroke-width="2" stroke-dasharray="3 3"/>')
    text(652, 246, "判轻界限 141 g", 15, muted)
    text(390, 294, "标定区域向左、向上各偏移 2 mm。")
    text(390, 326, f"首帧深度轮廓距标定边缘仅 {gap:.2f} mm。")
    text(390, 363, "无余量时通过，要求 3 mm 余量时弃权。", 18, safe, 700)
    return "\n".join(svg + ["</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "corner.svg").write_text(render(), encoding="utf-8", newline="\n")
