"""Paired geometric vs learned control on unseen layouts and v0.9 regressions."""
import json

import mujoco as mj

from clutter import ROOT, HEIGHT, WIDTH
from clutter_env import Table
from clutter_lab import attempt
from push_report import SEEDS, card

GROUPS = {"连续随机布局": tuple(range(97000,97012)), "v0.9 定向回归": SEEDS}
MODES = {"push":"几何规划","joint":"联合 PPO"}


def stats(rows):
    steps = [s for r in rows for s in r["log"]]
    pushes = [s for s in steps if s.get("kind")=="push"]
    early = sum(bool(scan["candidates"]) and bool(scan.get("push"))
                for r in rows for scan in r["scans"])
    return dict(settled=sum(r["count"] for r in rows), cleared=sum(r["success"] for r in rows),
                pushes=len(pushes), proactive=early,
                pushed=sum(s["reason"]=="pushed" for s in pushes),
                force=sum(s["reason"]=="force" for s in pushes),
                damage=sum(s["reason"]=="damage" for s in steps),
                contacts=sum(bool(s["contacts"]) for s in steps),
                seconds=round(sum(r["scans"][-1]["time"] for r in rows)/len(rows),2))


def render(data):
    page = ["""<!doctype html><html lang="zh"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Panda · 联合 PPO 对照实验</title><style>
    body{background:#101924;color:#eff6fa;font:16px/1.6 system-ui;max-width:1280px;margin:auto;padding:3vw}
    h2,b{color:#7ce5cc}details{border-top:1px solid #486070;padding:12px 0}
    summary{cursor:pointer;font-size:18px}section{display:flex;overflow:auto;gap:10px}
    figure{margin:0;flex:0 0 192px;background:#1c2c3b;border-radius:8px;overflow:hidden}
    figcaption{padding:10px;font-size:14px}figure svg{width:100%}
    table{border-collapse:collapse;white-space:nowrap}th,td{padding:8px 14px;text-align:right}
    th{background:#223748}td{border-bottom:1px solid #486070}</style>
    <svg width="0" height="0"><defs><marker id="tip" markerWidth="5" markerHeight="5"
    refX="5" refY="2.5" orient="auto"><path fill="#fce65e" d="M0 0L5 2.5L0 5Z"/></marker></defs></svg>
    <h1>推拨与抓取 · 几何规划和联合 PPO</h1>
    <p>同一初始布局、材质、RGB-D 与低层触觉策略。几何规划优先抓取，联合 PPO 对抓取和推拨一起评分。
    训练使用 1,536 桌近似模拟和 24 桌 MuJoCo 微调。下表均为独立的 MuJoCo 测试，按静止入位计分。</p>
    <p>展开布局查看各步决策。黄色箭头表示计划推拨，下一帧为新观测。提前推指仍有抓位时推拨。
    策略概率表示该动作在所有候选中的选择概率，不代表成功率。入位数不同的布局默认展开。
    pass 入位 · pushed 已推移 · force 限力撤回 · damage 损伤。损伤和邻物接触按动作计数。</p>"""]
    output = {}
    for title,seeds in GROUPS.items():
        page.append(f"<h2>{title} · {len(seeds)} 桌</h2>")
        page.append("<section><table><tr><th>策略<th>入位<th>清台<th>推拨<th>提前推<th>已推移"
                    "<th>限力<th>损伤<th>邻物接触<th>平均仿真秒</tr>")
        group = output[title] = {}
        for order,label in MODES.items():
            rows = [data[seed,order][0] for seed in seeds]
            summary = stats(rows)
            print(title,order,summary)
            group[order] = dict(summary=summary,rows=rows)
            cells = [label,f'{summary["settled"]}/{3*len(rows)}',f'{summary["cleared"]}/{len(rows)}',
                     *list(summary.values())[2:]]
            page.append("<tr>"+"".join(f"<td>{v}</td>" for v in cells)+"</tr>")
        page.append("</table></section>")
        for seed in seeds:
            a,b = (data[seed,m][0] for m in MODES)
            assert a["scans"][0]["objects"]==b["scans"][0]["objects"]
            opened = " open" if a["count"]!=b["count"] else ""
            page.append(f'<details{opened}><summary>布局 {seed}　几何 {a["count"]} 件　<b>PPO {b["count"]} 件</b></summary>')
            for order,label in MODES.items():
                row,frames = data[seed,order]
                assert row["seed"]==seed and row["order"]==order
                page.append(f'<p>{label} · {row["scans"][-1]["time"]:.1f} 秒</p><section>')
                for args in zip(row["scans"],row["log"]+[None],frames,strict=True):
                    tile = card(*args)
                    scan = args[0]
                    if "probability" in scan:
                        policy = f'<br>{scan["action_count"]} 个候选 · 策略概率 {scan["probability"]:.1%}'
                        tile = tile.replace("</figcaption>",policy+"</figcaption>")
                    page.append(tile)
                page.append("</section>")
            page.append("</details>")
    (ROOT/"joint_results.json").write_text(json.dumps(output,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    (ROOT/"joint_comparison.html").write_text("\n".join(page)+"\n</html>\n",encoding="utf-8")


if __name__=="__main__":
    env = Table()
    data = {}
    with mj.Renderer(env.m,HEIGHT,WIDTH) as renderer:
        for seeds in GROUPS.values():
            for seed in seeds:
                for order in MODES:
                    frames = []
                    row = attempt(env,renderer,seed,order,False,frames)
                    data[seed,order] = row,frames
    render(data)
