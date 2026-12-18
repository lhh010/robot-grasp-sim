"""Paired geometric vs learned control on unseen layouts and v0.9 regressions."""
from robot_grasp.paths import DATA_DIR, REPORTS
import json

import mujoco as mj
import numpy as np

from robot_grasp.clutter.clutter import HEIGHT, WIDTH
from robot_grasp.clutter.clutter_env import Table
from robot_grasp.clutter.clutter_lab import attempt
from robot_grasp.clutter.push_report import SEEDS, card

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


def prediction_errors(rows):
    """Evaluate only observed outcomes of executed actions, never alternatives."""
    from robot_grasp.exploration.risk_policy import MID
    residuals, errors, reference = [],[],[]
    for row in rows:
        for scan,step in zip(row["scans"],row["log"]):
            after = scan.get("after_probe")
            if after:
                truth = np.array(step["material"])
                errors.append(abs(truth-after["material"]))
                reference.append(abs(truth-MID))
            pred = after or scan["forecast"]
            residuals.append([(pred["success"]-(step["reason"] in ("pass","pushed")))**2,
                              (pred["damage"]-(step["reason"]=="damage"))**2,
                              abs(pred["seconds"]-step["duration"])])
    scores = np.mean(residuals,axis=0)
    return dict(actions=len(residuals),probes=len(errors),
                success_brier=scores[0],damage_brier=scores[1],seconds_mae=scores[2],
                material_mae=np.mean(errors,axis=0).tolist() if errors else None,
                midpoint_mae=np.mean(reference,axis=0).tolist() if errors else None)


def touch_metrics(rows):
    """Compare two forecasts on exactly the same completed touches and outcomes."""
    pairs = [(s,a) for row in rows for s,a in zip(row["scans"],row["log"]) if "touch" in s]
    done = [(s,a) for s,a in pairs if "before_close" in s]
    result = dict(attempts=len(pairs),completed=len(done),
                  seconds=sum(s["touch"]["seconds"] for s,_ in pairs),
                  exploration_damage=sum(s["touch"]["result"]=="damage" for s,_ in pairs))
    if done:
        y = np.array([a["reason"]=="damage" for _,a in done],float)
        result["damage"] = int(y.sum())
        for key in ("forecast","before_close"):
            p = np.array([s[key]["damage"] for s,_ in done])
            diff = p[y==1,None]-p[y==0]
            auc = float(np.mean((diff>0)+.5*(diff==0))) if diff.size else None
            result[key] = dict(brier=float(np.mean((p-y)**2)),
                               correct=int(np.sum((p>=.5)==y)),
                               false_alarms=int(np.sum((p>=.5)*(1-y))),auc=auc,
                               detected=int(np.sum((p>=.5)*y)))
        result["mae"] = np.mean([abs(np.array(s["before_close"]["material"])-a["material"])
                                 for s,a in done],axis=0).tolist()
    return result


def exploration_stats(rows):
    attempts = [s["exploration"] for r in rows for s in r["scans"] if "exploration" in s]
    counts = [sum(len(a["cycles"])==n for a in attempts) for n in range(3)]
    return dict(counts=counts,seconds=round(sum(a["seconds"] for a in attempts),3),
                light=sum(t["pressure"]==.24 for a in attempts for t in a["cycles"]),
                standard=sum(t["pressure"]==.32 for a in attempts for t in a["cycles"]))


def render(data,risk=False,active=False,adaptive=False):
    active = active or adaptive
    risk = risk or active
    modes = {**MODES,"risk":"风险 PPO"} if risk else MODES
    prefix = "risk" if risk else "joint"
    heading = "几何规划、联合 PPO 和风险 PPO" if risk else "几何规划和联合 PPO"
    extra = ("风险 PPO 用独立的 36 桌探索数据学习材质、动作结果与耗时。"
             "预测成功指抓取入位或推移超过 3 mm，推移未必解锁抓位。试提后更新风险并选择夹力修正量。"
             if risk else "")
    if active:
        modes["active"] = "主动触觉"
        prefix,heading = "active","主动触觉与三种基线"
        extra += "主动触觉在闭合前先轻触、微压、短程试载并卸压，再更新损伤概率和夹力上限。"
    if adaptive:
        modes["adaptive"] = "自适应探索"
        prefix,heading = "adaptive","自适应探索与四种基线"
        extra += "自适应策略根据视觉和接触前风险决定是否探索及首轮压力，再根据首轮触觉决定是否换档复测。"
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
    <h1>推拨与抓取 · """+heading+"""</h1>
    <p>同一初始布局、材质、RGB-D 与低层触觉策略。几何规划优先抓取，联合 PPO 对抓取和推拨一起评分。
    联合 PPO 训练使用 1,536 桌近似模拟和 24 桌 MuJoCo 微调。"""+extra+"""下表均为独立的 MuJoCo 测试，按静止入位计分。</p>
    <p>展开布局查看各步决策。黄色箭头表示计划推拨，下一帧为新观测。提前推指仍有抓位时推拨。
    策略概率表示该动作在所有候选中的选择概率，不代表成功率。入位数不同的布局默认展开。
    pass 入位 · pushed 已推移 · force 限力撤回 · damage 损伤。损伤和邻物接触按动作计数。</p>"""]
    output = {}
    if risk:
        page.append("<h2>全部布局 · 含定向回归</h2>")
        for m,label in modes.items():
            all_rows = [data[s,m][0] for seeds in GROUPS.values() for s in seeds]
            st = stats(all_rows)
            split = ""
            if adaptive:
                picks = [a for r in all_rows for a in r["log"] if a.get("kind")!="push"]
                damaged = sum(a["reason"]=="damage" for a in picks)
                split = f'（抓取 {damaged}/{len(picks)}，推拨 {st["damage"]-damaged}/{st["pushes"]}）'
            page.append(f'<p><b>{label}</b>　入位 {st["settled"]}/{3*len(all_rows)}　'
                        f'清台 {st["cleared"]}/{len(all_rows)}　损伤 {st["damage"]} 次{split}　'
                        f'平均 {st["seconds"]:.2f} 仿真秒</p>')
        if adaptive:
            summary = exploration_stats([data[s,"adaptive"][0] for seeds in GROUPS.values() for s in seeds])
            skip,one,two = summary["counts"]
            page.append(f'<h2>自适应探索</h2><p>跳过 {skip} 次，探索一轮 {one} 次，探索两轮 {two} 次。'
                        f'共用 {summary["seconds"]:.2f} 仿真秒。0.24 N 微压 {summary["light"]} 轮，'
                        f'0.32 N 微压 {summary["standard"]} 轮。两轮共用接近动作。</p>')
        if active:
            metrics = touch_metrics([data[s,"active"][0] for seeds in GROUPS.values() for s in seeds])
            n = metrics["completed"]
            page.append(f'<h2>固定主动触觉的风险预测</h2><p>完成 {n}/{metrics["attempts"]} 次探索，'
                        f'探索用时共 {metrics["seconds"]:.2f} 秒，探索阶段损伤 {metrics["exploration_damage"]} 次。'
                        '只比较探索完成的抓取，两次预测均对照同一动作最后的结果。推拨不参与此项。'
                        'Brier 分数越低越好，分类阈值为 50%。AUC 衡量损伤动作能否排在未损伤动作之前，越高越好。'
                        '夹力目标连续随预测调整，不使用此分类阈值。</p>')
            if n:
                for key,label in (("forecast","接触前"),("before_close","微压试载后")):
                    score = metrics[key]
                    auc = "—" if score["auc"] is None else f'{score["auc"]:.3f}'
                    page.append(f'<p>{label} · Brier {score["brier"]:.4f}　'
                                f'AUC {auc}　分类正确 {score["correct"]}/{n}　'
                                f'检出损伤 {score["detected"]}/{metrics["damage"]}　误报 {score["false_alarms"]}</p>')
                mass,mu,k = metrics["mae"]
                page.append(f'<p>正式闭合前的平均绝对误差 · 质量 {mass*1000:.1f} g　摩擦系数 {mu:.3f}　刚度 {k:.1f} N/m</p>')
        errors = prediction_errors([data[s,"risk"][0] for seeds in GROUPS.values() for s in seeds])
        if errors["probes"]:
            page.append("<p>风险 PPO 试提后的材质预测与固定猜测对照，数值为平均绝对误差。</p>")
            for tag,label in (("material_mae","网络"),("midpoint_mae","取参数范围中点")):
                mass,mu,k = errors[tag]
                page.append(f'<p>{label}　质量 {mass*1000:.1f} g　摩擦系数 {mu:.3f}　刚度 {k:.1f} N/m</p>')
    for title,seeds in GROUPS.items():
        page.append(f"<h2>{title} · {len(seeds)} 桌</h2>")
        page.append("<section><table><tr><th>策略<th>入位<th>清台<th>推拨<th>提前推<th>已推移"
                    "<th>限力<th>损伤<th>邻物接触<th>平均仿真秒</tr>")
        group = output[title] = {}
        for order,label in modes.items():
            rows = [data[seed,order][0] for seed in seeds]
            summary = stats(rows)
            print(title,order,summary)
            group[order] = dict(summary=summary,rows=rows)
            cells = [label,f'{summary["settled"]}/{3*len(rows)}',f'{summary["cleared"]}/{len(rows)}',
                     *list(summary.values())[2:]]
            page.append("<tr>"+"".join(f"<td>{v}</td>" for v in cells)+"</tr>")
        page.append("</table></section>")
        if active:
            group["active"]["touch_metrics"] = touch_metrics(group["active"]["rows"])
        if adaptive:
            group["adaptive"]["exploration"] = exploration_stats(group["adaptive"]["rows"])
        if risk:
            metrics = prediction_errors(group["risk"]["rows"])
            group["risk"]["prediction_errors"] = metrics
            page.append(f'<p>风险 PPO · {metrics["actions"]} 次执行动作的最终预测，'
                        f'成功 / 损伤 Brier 分数为 {metrics["success_brier"]:.3f} / '
                        f'{metrics["damage_brier"]:.3f}（越低越好），耗时平均绝对误差 '
                        f'{metrics["seconds_mae"]:.2f} 秒。</p>')
            if metrics["probes"]:
                mass,mu,k = metrics["material_mae"]
                page.append(f'<p>{metrics["probes"]} 次试提的平均绝对误差为质量 {mass*1000:.1f} g，'
                            f'摩擦系数 {mu:.3f}，刚度 {k:.1f} N/m。</p>')
        for seed in seeds:
            runs = [data[seed,m][0] for m in modes]
            assert all(r["scans"][0]["objects"]==runs[0]["scans"][0]["objects"] for r in runs)
            opened = " open" if len({r["count"] for r in runs})>1 else ""
            counts = "　".join(f'{modes[r["order"]]} {r["count"]} 件' for r in runs)
            page.append(f'<details{opened}><summary>布局 {seed}　<b>{counts}</b></summary>')
            for order,label in modes.items():
                row,frames = data[seed,order]
                assert row["seed"]==seed and row["order"]==order
                page.append(f'<p>{label} · {row["scans"][-1]["time"]:.1f} 秒</p><section>')
                for args in zip(row["scans"],row["log"]+[None],frames,strict=True):
                    tile = card(*args)
                    scan = args[0]
                    if "probability" in scan:
                        policy = f'<br>{scan["action_count"]} 个候选 · 策略概率 {scan["probability"]:.1%}'
                        if "forecast" in scan:
                            for key,label in (("forecast","规划"),("after_probe","试提")):
                                if key=="after_probe" and "exploration" in scan:
                                    exp = scan["exploration"]
                                    plan = " → ".join(f'{c["pressure"]:.2f} N' for c in exp["cycles"]) or "跳过"
                                    policy += f'<br>探索 {plan} · {exp["seconds"]:.2f} 秒'
                                    if "before_close" in scan:
                                        policy += f'<br>夹力上限 {scan["before_close"]["cap"]:.2f} N'
                                elif key=="after_probe" and "touch" in scan:
                                    t = scan["touch"]
                                    policy += f'<br>触探 {t["seconds"]:.2f} 秒 · {t["peak"]:.2f} N'
                                    if "before_close" in scan:
                                        pre = scan["before_close"]
                                        policy += (f'<br>闭合前损伤风险 {pre["damage"]:.1%}'
                                                   f'<br>刚度 {pre["material"][2]:.0f} N/m · 上限 {pre["cap"]:.2f} N')
                                if key not in scan:
                                    continue
                                est = scan[key]
                                policy += (f'<br>{label} · 成功 {est["success"]:.0%}'
                                           f'<br>损伤 {est["damage"]:.0%} · {est["seconds"]:.1f} 秒')
                                if "material" in est:
                                    mass,mu,k = est["material"]
                                    policy += (f'<br>估计 {1000*mass:.0f} g · μ {mu:.2f}'
                                               f'<br>刚度 {k:.0f} N/m<br>夹力 {est["offset"]:+.3f} N')
                        tile = tile.replace("</figcaption>",policy+"</figcaption>")
                    page.append(tile)
                page.append("</section>")
            page.append("</details>")
    (DATA_DIR / f"{prefix}_results.json").write_text(json.dumps(output,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    (REPORTS / f"{prefix}_comparison.html").write_text("\n".join(page)+"\n</html>\n",encoding="utf-8")


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--risk",action="store_true")
    parser.add_argument("--active",action="store_true")
    parser.add_argument("--adaptive",action="store_true")
    args = parser.parse_args()
    args.active = args.active or args.adaptive
    risk = args.risk or args.active
    orders = list(MODES)+(["risk"] if risk else [])+(["active"] if args.active else [])
    if args.adaptive:
        orders.append("adaptive")
    env = Table()
    data = {}
    with mj.Renderer(env.m,HEIGHT,WIDTH) as renderer:
        for seeds in GROUPS.values():
            for seed in seeds:
                for order in orders:
                    frames = []
                    row = attempt(env,renderer,seed,order,False,frames)
                    data[seed,order] = row,frames
    render(data,risk,args.active,args.adaptive)
