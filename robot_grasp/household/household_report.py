"""Check stored rollouts and build the self-contained formal comparison."""
from robot_grasp.paths import PROJECT
import csv
import json

import numpy as np

from robot_grasp.household.household_learning import CLASSES, fit, summary
from robot_grasp.household.mug_grasp_samples import PARTS, summarize
from robot_grasp.vision.vision_lab import png

ROOT = PROJECT/"experiments"
H,M = ROOT/"household",ROOT/"mug"
NAMES = dict(ball="弹力球",egg="鸡蛋",bottle="矿泉水瓶",mug="马克杯",unknown="拒识",
             body="杯身",rim="杯沿",handle="把手")
ARMS = dict(legacy="旧几何 · 已知类别",fixed_known="已知初始中心与类别",
            geometry_adaptive="深度几何 + 自适应",learned_adaptive="学习姿态 + 自适应",
            learned_no_explore="学习姿态 · 关闭额外探索")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(labels,rows):
    def line(cells,tag):
        return "<tr>"+"".join(f"<{tag}>{v}</{tag}>" for v in cells)+"</tr>"
    return "<section><table>"+line(labels,"th")+"".join(line(r,"td") for r in rows)+"</table></section>"


def verify_mugs(folder):
    rows = [json.loads(line) for line in (folder/"attempts.jsonl").read_text().splitlines()]
    with (folder/"attempts.csv").open(newline="",encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    assert summarize(rows)==read(folder/"summary.json")
    with np.load(folder/"frames.npz",allow_pickle=False) as f:
        ids = f["scene_id"].tolist()
        assert len(set(ids))==len(ids) and set(ids)=={r["scene_id"] for r in rows}
        assert f["depth_0p1mm"].shape==f["rgb"].shape[:3]
        images = dict(zip(ids,f["rgb"],strict=True))
    for row,export in zip(rows,csv_rows,strict=True):
        for key in ("scene_id","candidate","part","mode","reason","part_success"):
            assert str(row[key])==export[key]
        pair = "/".join([row["part"]]*2)
        lift = row["lift_pairs"].get(pair,0)>=3
        assert row["target_pair_on_lift"]==lift
        assert row["part_success"]==(row["placed"] and lift)
    return rows,images


def main():
    trials = read(H/"fit_data.json")
    results = read(H/"results.json")
    test = results["results"]
    assert results["summary"]==summary(test)
    seeds = [r["seed"] for g in (trials["train"],trials["valid"],test) for r in g]
    assert len(seeds)==len(set(seeds))==96
    assert sum(len(r["trials"]) for r in trials["train"])==200
    with np.load(H/"household_model.npz",allow_pickle=False) as w:
        for k,v in fit(trials["train"]).items():
            np.testing.assert_allclose(v,w[k],atol=1e-8)
    legacy = {r["seed"]:r for r in read(H/"legacy.json")}
    calibrated = {r["seed"]:r for r in read(H/"recognition.json")["rows"]}
    assert set(legacy)==set(calibrated)=={r["seed"] for r in test}
    for r in test:
        base = legacy[r["seed"]]
        assert (r["name"],r["scale"])==(base["name"],base["scale"])
        r["arms"]["legacy"] = base
    page = ["""<!doctype html><html lang="zh"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>日用品抓取 · 姿态学习与部位接触</title><style>
    body{margin:auto;max-width:1050px;padding:3vw;background:#101a24;color:#edf4f7;font:16px/1.65 system-ui}
    h2,small,b,summary{color:#78e4c8}h2{margin-top:2em}section{overflow:auto}
    table{border-collapse:collapse;width:100%;white-space:nowrap}th,td{text-align:right;padding:9px;border-bottom:1px solid #324559}
    th{background:#243544}td:first-child,th:first-child{text-align:left}summary{cursor:pointer;padding:12px 0}
    img{width:225px;max-width:100%}details{border-bottom:1px solid #334559}
    </style><small>MUJOCO　/　PANDA　　0.14 + 0.15</small>
    <h1>日用品抓取 · 姿态学习与部位接触</h1>
    <p>每类测试 10 件，位置、朝向和尺寸配对。旧几何沿用已知类别、深度分位数定位和固定腕姿，将三个工位改为单物体窗口。深度几何与学习姿态共享相同的候选、相机和触觉策略，只有排序不同。</p>"""]
    scores = []
    for key,label in ARMS.items():
        group = [r["arms"][key] for r in test]
        scores.append([label,*[sum(r["arms"][key]["success"] for r in test if r["name"]==c) for c in CLASSES],
                       sum(t["success"] for t in group),sum(t["damage"] for t in group),
                       f'{np.mean([t["duration"] for t in group]):.2f}'])
    page.append(table(["策略",*[NAMES[c] for c in CLASSES],"总入位 / 40","损伤","仿真秒 / 件"],scores))
    for key in ("geometry_adaptive","legacy"):
        diff = np.array([int(r["arms"]["learned_adaptive"]["success"])-int(r["arms"][key]["success"]) for r in test])
        lo,hi = np.quantile(np.random.default_rng(83).choice(diff,(4000,len(diff))).mean(1)*100,[.025,.975])
        page.append(f'<p>学习姿态 + 自适应 相对 {ARMS[key]}，独赢 {sum(diff>0)} 次，独输 {sum(diff<0)} 次。'
                    f'配对自助法 95% 区间为 {lo:+.1f} 至 {hi:+.1f} 个百分点。</p>')
    page.append("<h2>识别与拒识</h2><p>仅用深度做分类。拒识后仍会尝试类别无关的抓取。归一化只更新分类头，不计为新的物理抓放。</p>")
    page.append(table(["尺寸","场景数","原分类正确","原拒识","归一化正确"],[
        [size,len(g),sum(r["pred"]==r["name"] for r in g),sum(r["pred"]=="unknown" for r in g),
         sum(calibrated[r["seed"]]["calibrated"]==r["name"] for r in g)]
        for size in (.94,1.09) for g in [[r for r in test if r["scale"]==size]]]))
    for c in CLASSES:
        page.append(f'<details><summary>{NAMES[c]} · 展开逐场结果</summary>')
        page.append(table(["种子","尺寸","原识别","归一化",*ARMS.values()],[
            [r["seed"],r["scale"],NAMES[r["pred"]],NAMES[calibrated[r["seed"]]["calibrated"]],
             *[r["arms"][k]["reason"] for k in ARMS]] for r in test if r["name"]==c]))
        page.append("</details>")
    page.append("""<p>pass 放稳 · damage 损伤 · slip 滑落 · touch_limit 触探限力 · empty 空夹。</p>
    <h2>马克杯 · 实际接触和完整抓放</h2>
    <p>部位采样使用仿真位姿生成候选。双指在指定部位接触至少 3 个采样点才计接触。提起阶段要求杯心高于 75 mm，正例还要求完整放稳。缩口组另有夹力设置，未合并为正式成功率。</p>""")
    entries,images,lines = [],{},[]
    for folder,label,n in (("standard","标准",234),("targeted_pilot","缩口试采",32),("targeted","缩口",120)):
        records,views = verify_mugs(M/folder)
        assert len(records)==n and not images.keys()&views.keys()
        entries.extend(records)
        images.update(views)
        for part in PARTS:
            sub = [r for r in records if r["part"]==part]
            if sub:
                lines.append([label,NAMES[part],len(sub),*[sum(r[k] for r in sub) for k in
                              ("target_pair_any","target_pair_on_lift","part_success","damaged")],
                              sum(r["reason"]=="slip" for r in sub)])
    page.append(table(["采集组","目标","尝试","双指接触","指定部位提起","正例","损伤","滑落"],lines))
    paired = read(M/"paired.json")
    assert len(paired)==32
    page.append("""<h2>杯子留出集 · 8 个相同布局</h2><p>每种策略每桌只计一次。部位方法固定使用标准候选 0，不能挑选事后最优姿态。几何和学习策略不指定部位，按实际双指提起位置核验。</p>""")
    lines = []
    for mode in ("risk","adaptive"):
        for key in ("geometry","learned",*PARTS):
            if key in PARTS:
                g = [r for r in entries if r["split"]=="holdout" and r["candidate"]==0 and r["part"]==key and r["mode"]==mode]
                line = [NAMES[key]+" · 真值候选",sum(r["placed"] for r in g),sum(r["part_success"] for r in g)]
            else:
                g = [r for r in paired if r["policy"]==key and r["mode"]==mode]
                line = ["深度几何" if key=="geometry" else "学习姿态",sum(r["success"] for r in g),sum(bool(r["confirmed"]) for r in g)]
            assert sorted((r["seed"],r["scale"]) for r in g)==[(970000+i,(.95,1.08)[i%2]) for i in range(8)]
            lines.append([mode,*line])
    page.append(table(["触觉模式","选点方式","放稳 / 8","放稳且部位确认"],lines))
    page.append("<p>risk 保留接触反馈，关闭额外探索。adaptive 根据状态决定是否额外触探。标准组 legacy 的 10 帧与 v0.14 马克杯测试布局重合，不应并入训练集。</p>")
    for seed in range(970000,970008):
        sub = [r for r in entries if r["seed"]==seed]
        page.append(f'<details><summary>留出场景 {seed} · 相机与接触记录</summary>')
        page.append(f'<img alt="杯子俯视图" src="data:image/png;base64,{png(images[sub[0]["scene_id"]])}">')
        page.append(table(["目标","候选","模式","结果","峰值 N","提起阶段双指部位及采样次数"],[
            [NAMES[r["part"]],r["candidate"],r["mode"],r["reason"],r["peak_N"],
             ", ".join(f"{p} × {count}" for p,count in r["lift_pairs"].items()) or "—"] for r in sub]))
        page.append("</details>")
    (ROOT/"household_comparison.html").write_text("\n".join(page)+"\n</html>\n",encoding="utf-8")
    print(len(test),"test scenes,",len(entries),"samples,",len(images),"RGB-D frames,",len(paired),"paired attempts")


if __name__=="__main__":
    main()
