"""Draw the 145 g counterexample from archived contacts. Run from project root."""
from math import atan2

from experiments.box_support.run import ROOT, previous, trials


def render():
    row = trials.read_xz(previous.ROOT / "holdout/068.xz")[2]
    case = trials.read_xz(ROOT / "history/cases.json.xz")[70]
    if row["args"] != case["args"] or row["args"][4:6] != [9480103, 145]:
        raise ValueError("example drift")
    points = [(1000*(x-.39), 1000*(y+.12)) for x, y, _ in row["contacts"][419]]
    points.sort(key=lambda p: atan2(p[1], p[0]))
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 440" width="800" height="440">',
           '<title>52 mm 方盒 · 第 420 步四个承重点，每点约 36.25 g</title>',
           '<rect width="800" height="440" fill="#f7f9fb"/>',
           '<g text-anchor="middle" font-family="sans-serif" fill="#18324b">',
           '<path d="M400 24v392" stroke="#d3dce5"/>']
    for cx, width in ((200, 72), (600, 96)):
        coords = [(cx + 3*x, 205 - 3*y) for x, y in points]
        active = [max(abs(x), abs(y)) <= width/2 for x, y in points]
        value = case["stress"]["readouts"][str(width)]["estimate"]
        size = 3 * width
        polygon = " ".join(f"{x:.2f},{y:.2f}" for x, y in coords)
        svg.extend([f'<text x="{cx}" y="36" font-weight="bold" font-size="20">{width} mm 感应区</text>',
                    f'<rect x="{cx-size/2}" y="{205-size/2}" width="{size}" height="{size}" '
                    'fill="#dcf3ee" stroke="#16756b" stroke-width="2"/>',
                    f'<polygon points="{polygon}" fill="#8ea7cc" fill-opacity=".4" '
                    'stroke="#3e5f91" stroke-width="2.5"/>'])
        for (x, y), on in zip(coords, active, strict=True):
            color = "#12695c" if on else "#be3d23"
            svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="8" fill="{color}" stroke="white" stroke-width="2"/>')
            if not on:
                svg.append(f'<path d="M{x-3:.2f},{y-3:.2f}l6 6m-6 0l6 -6" stroke="white" stroke-width="2"/>')
        svg.append(f'<text x="{cx}" y="386" font-weight="bold" font-size="19">'
                   f'测到 {sum(active)}/4 个承重点</text>')
        svg.append(f'<text x="{cx}" y="415" font-size="17">压力流单读估重 {value:.1f} g</text>')
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (ROOT / "support.svg").write_text(render(), encoding="utf-8", newline="\n")
