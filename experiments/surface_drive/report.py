"""Build friction-stratified tables and paired counts."""
import json
from pathlib import Path

from experiments.rigid_drive.exposure import summarize
from robot_grasp.so101 import surface_drive as s

ROOT = Path("experiments/surface_drive")


def generate():
    data = json.loads((ROOT/"holdout/summary.json").read_bytes())
    reports = data["surfaces"]
    records = {name: [] for name in reports}
    for row, args in zip(s.a.shards(ROOT/"holdout"), s.jobs("holdout"), strict=True):
        outcome = s.case(row, args)
        for name in reports:
            entry = {}
            for m in s.MODES:
                if m in outcome[name]:
                    r = s.a.run_of(row[name], m)
                    entry[m] = dict(strict=outcome[name][m]["strict"], normal_Ns=r["normal_Ns"], peak=r["peak"])
            records[name].append(entry)
    table = ["| 摩擦 | 驱动 N | 严格 | 碰撞 | 高载 | 释放 | 报警 | 搬运失载 | 放置前中止 | 峰值 N | 秒 | 同成功冲量 N·s |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    pairs = ["| 对照 | 严格增 / 减 | 严格差 95% 区间 | 碰撞增 / 减 | 高载增 / 减 | 释放增 / 减 |",
             "|---|---|---|---|---|---|"]
    def compare(name, change):
        def delta(key):
            x = change[key]
            return f"{len(x['added'])} / {len(x['removed'])}"
        pairs.append(f"| {name} | {delta('strict')} | {change['strict']['interval']} | {delta('collision')} | {delta('high')} | {delta('released')} |")
    for name, mu in s.SURFACES.items():
        report = reports[name]
        exposure = summarize(records[name], s.MODES)
        for m, drive in s.d.TARGETS.items():
            t = report["totals"][m]
            common = exposure[m]["common"]
            cost = "—" if not common else f"{common['mean']:.3f} (n={common['n']})"
            metrics = " | ".join(str(t[k]) for k in ("strict","collision","high","released","alarm","carry_loss","prior_abort"))
            table.append(f"| {mu} | {drive:.2f} | {metrics} | {t['peak']:.3f} | {t['seconds']/report['paired']:.3f} | {cost} |")
            if m != "guard":
                compare(f"μ={mu}，{drive:.2f} 相对 0.85 N", report["changes"][m+"_vs_guard"])
    for m, drive in s.d.TARGETS.items():
        compare(f"{drive:.2f} N，1.15 相对 1.0", data["paired"][m]["changes"]["rough_vs_original"])
    groups = ["| 形状 / 尺寸 mm / 质量 g | μ=1.0 各档严格成功 | μ=1.15 各档严格成功 |", "|---|---|---|"]
    for shape, w, h, mass in s.OBJECTS["holdout"]:
        subset = [x for x in data["cases"] if x["args"][1:4] == [shape,w,h] and x["args"][-1] == mass]
        def line(name):
            return " / ".join(str(sum(x[name].get(k,{}).get("strict", False) for x in subset)) for k in s.MODES)
        groups.append(f"| {shape} {w}×{h} / {mass} | {line('original')} | {line('rough')} |")
    return "\n\n".join("\n".join(x) for x in (table,pairs,groups))+"\n"


if __name__ == "__main__":
    (ROOT/"tables.md").write_text(generate(), encoding="utf8", newline="\n")
