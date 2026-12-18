"""Paired push-grasp benchmark and self-contained camera report."""
from robot_grasp.paths import DATA_DIR, REPORTS
import json
from html import escape

import mujoco as mj

from robot_grasp.clutter.clutter import HEIGHT, WIDTH
from robot_grasp.clutter.clutter_env import Table
from robot_grasp.clutter.clutter_lab import attempt
from robot_grasp.vision.rgbd import project

# A clearable control and seven deliberately selected blocked layouts.
SEEDS = (96000,96004,96006,96009,96014,96023,96071,96073)


def card(scan, step, image):
    arrow = ""
    caption = "结束"
    if step:
        caption = f'抓取 {step["target"]} · {step["reason"]}'
        if step.get("kind")=="push":
            a = step["choice"]
            p = scan["objects"][a["index"]]
            dx,dy = [d*a["mm"]/1000 for d in a["direction"]]
            x,y = project(p["x"],p["y"],p["top"])
            u,v = project(p["x"]+dx,p["y"]+dy,p["top"])
            arrow = f'<path d="M{x} {y} L{u} {v}" stroke="#fce65e" stroke-width="5" marker-end="url(#tip)"/>'
            caption = (f'推拨 {step["target"]} · {step["reason"]}<br>'
                       f'计划 {a["mm"]} / 实测 {step["achieved_mm"]} mm')
        caption += f'<br>峰值 {step["peak_N"]} N'
    elif scan["issue"]:
        caption = escape(scan["issue"])
    elif scan["objects"]:
        caption = "停止 · 无可执行动作"
    return f"""<figure><svg viewBox="0 0 384 320">
    <image width="384" height="320" href="data:image/png;base64,{image}"/>{arrow}</svg>
    <figcaption>{scan['time']:.1f} s · 可抓 {len(set(c['index'] for c in scan['candidates']))} 件
    <br>{caption}</figcaption></figure>"""


def render(rows, images):
    pairs = sorted(zip(rows,images,strict=True),key=lambda z:(z[0]["seed"],z[0]["order"]))
    (DATA_DIR / "push_results.json").write_text(json.dumps([r for r,_ in pairs],indent=2),encoding="utf-8")
    page = ["""<!doctype html><html lang="zh"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Panda · 推拨与抓取</title><style>
    body{background:#101924;color:#eff6fa;font:16px/1.6 system-ui;max-width:1240px;margin:auto;padding:3vw}
    h2,b{color:#7ce5cc}details{border-top:1px solid #486070;padding:16px 0}
    summary{cursor:pointer;font-size:20px}section{display:flex;overflow:auto;gap:10px}
    figure{margin:0;flex:0 0 192px;background:#1c2c3b;border-radius:8px;overflow:hidden}
    figcaption{padding:10px;font-size:14px}figure svg{width:100%}</style>
    <svg width="0" height="0"><defs><marker id="tip" markerWidth="5" markerHeight="5"
    refX="5" refY="2.5" orient="auto"><path fill="#fce65e" d="M0 0L5 2.5L0 5Z"/></marker></defs></svg>
    <h1>Panda · 推拨与抓取</h1>
    <p>定向回归集，含 1 个可直接清台的布局和 7 个抓取受阻的布局。每组使用相同初始状态、材质和触觉 PPO。
    黄色箭头表示计划推拨，下一帧是撤回后的新观测。位移沿计划方向测量。</p>
    <p>pass 入位 · pushed 已推移 · force 限力撤回 · damage 损伤。最终计数以静止入位为准。</p>"""]
    for order,label in (("plan","只抓取"),("push","推拨与抓取")):
        group = [r for r in rows if r["order"]==order]
        seconds = sum(r["scans"][-1]["time"] for r in group)/len(group)
        page.append(f'<h2>{label}　入位 {sum(r["count"] for r in group)}/{3*len(group)}'
                    f'　清台 {sum(r["success"] for r in group)}/{len(group)}　平均 {seconds:.1f} 仿真秒</h2>')
    for i in range(0,len(pairs),2):
        a,b = pairs[i][0],pairs[i+1][0]
        assert a["seed"]==b["seed"] and a["scans"][0]["objects"]==b["scans"][0]["objects"]
        opened = " open" if b["count"]>a["count"] and b["success"] else ""
        page.append(f'<details{opened}><summary>布局 {a["seed"]}　<b>{a["count"]} → {b["count"]} 件</b></summary>')
        for r,frames in pairs[i:i+2]:
            label = "只抓取" if r["order"]=="plan" else "推拨与抓取"
            page.append(f'<p>{label}</p><section>')
            for args in zip(r["scans"],r["log"]+[None],frames,strict=True):
                page.append(card(*args))
            page.append("</section>")
        page.append("</details>")
    (REPORTS / "push_comparison.html").write_text("\n".join(page)+"\n</html>\n",encoding="utf-8")


if __name__=="__main__":
    env = Table()
    rows, images = [], []
    with mj.Renderer(env.m,HEIGHT,WIDTH) as renderer:
        for seed in SEEDS:
            for order in ("plan","push"):
                images.append([])
                rows.append(attempt(env,renderer,seed,order,False,images[-1]))
    render(rows,images)
