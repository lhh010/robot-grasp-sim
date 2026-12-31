"""Rebuild the paired, seed-by-geometry diagnostic for the original 8 mm failures."""
import json
import lzma
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INK, SUBTLE, PASS, MISS, ERROR = "#162e41", "#465d70", "#007969", "#dbe3ea", "#b73713"


def render():
    path = ROOT / "regression/holdout/cases.json.xz"
    cases = json.loads(lzma.decompress(path.read_bytes()))
    seeds = sorted({c["args"][4] for c in cases})
    shapes = list(dict.fromkeys(tuple(c["args"][1:4]) for c in cases))
    data = {(tuple(c["args"][1:4]), *c["args"][4:6]): c for c in cases}
    if len(seeds) != 12 or len(shapes) != 5 or len(data) != 120:
        raise ValueError("expected the original paired cohort")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="392" viewBox="0 0 960 392" role="img">',
           '<title>原始样本四向压力复验。每格是一对同种子同几何的 135 g 与 155 g 物品。</title>',
           '<rect width="960" height="392" fill="#f8fafc"/>',
           '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">']

    def label(x, y, value, size=16, color=INK, weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}">{value}</text>')

    label(28, 40, "每轴偏差 8 mm 时，哪些轻物能被稳定识别？", 24, weight=700)
    label(29, 69, "原始压力流，每行 12 个种子。左右对应位置使用同一对物品，左起为 9460100 至 9460111。", 16, SUBTLE)
    for i, (kind, width, height) in enumerate(shapes):
        name = "方盒" if kind == "box" else "圆柱"
        label(29, 152 + 34*i, f"{name}  {width}×{height} mm")
    for x0, method, title in ((180, "guard_8", "旧标定，预留 3 mm"),
                              (580, "calibrated_8", "四边重标定，复核四角")):
        label(x0, 111, title, 19, weight=700)
        hits = errors = 0
        for i, shape in enumerate(shapes):
            for j, seed in enumerate(seeds):
                light, heavy = [data[shape, seed, m]["stress"]["votes"][method] for m in (135, 155)]
                correct, wrong = all(light), any(heavy)
                hits += correct
                errors += wrong
                x, y = x0 + 29*j, 133 + 34*i
                svg.append(f'<rect x="{x}" y="{y}" width="24" height="24" rx="3" fill="{PASS if correct else MISS}"/>')
                if wrong:
                    svg.append(f'<path d="M{x+5} {y+5}l14 14m0-14l-14 14" stroke="{ERROR}" stroke-width="4"/>')
        label(x0, 327, f"轻物覆盖  {hits}/60", 18, PASS, 700)
        label(x0+180, 327, f"重判轻  {errors}/60", 18, ERROR if errors else INK, 700)
    svg.append(f'<path d="M550 94v241M28 347h904" stroke="{MISS}" stroke-width="2"/>')
    for x, color, text in ((30, PASS, "轻物四向均判轻"), (265, MISS, "轻物未通过全部方向")):
        svg.append(f'<rect x="{x}" y="361" width="18" height="18" fill="{color}" rx="2"/>')
        label(x+27, 376, text, color=SUBTLE)
    svg.append(f'<path d="M582 363l14 14m0-14l-14 14" stroke="{ERROR}" stroke-width="4"/>')
    label(607, 376, "同组重物至少一次被判轻", color=SUBTLE)
    return "\n".join(svg + ["</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "coverage.svg").write_text(render(), encoding="utf-8", newline="\n")
