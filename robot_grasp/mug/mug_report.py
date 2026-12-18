"""Build the v0.16 paired report from saved simulator outcomes."""
from collections import Counter
import json
from robot_grasp.mug.mug_benchmark import TEST
from robot_grasp.mug.mug_policy import ROOT, matched


def report():
    groups = {}
    for stem in ("legacy","baselines","results","ablation"):
        for row in json.loads((ROOT/(stem+".json")).read_text()):
            groups.setdefault(row["policy"],[]).append(row)
    for rows in groups.values():
        if [(r["seed"],r["scale"]) for r in rows]!=TEST:
            raise ValueError("unpaired or incomplete results")
        for r in rows:
            if "part" in r and r["confirmed"]!=(r["success"] and matched(r["part"],r["lift"])):
                raise ValueError("contact label mismatch")
    lines = [
        "# v0.16 马克杯多方向抓取与防滑控制",
        "",
        "每种策略在同样的 24 个场景各尝试一次。前 8 个复用 v0.15 留出场景，后 16 个是新场景。尺寸交替为 0.95 和 1.08 倍。只测试仿真中直立、单独摆放的马克杯。每次重置后使用相同的扰动种子。不同策略的时长包含失败后的撤回，提前中止会缩短平均时间。",
        "",
        "## 自主选择",
        "",
        "| 方案 | 放稳 / 24 | 后 16 场放稳 | 损伤 | 滑落 | 平均仿真秒 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key,name in (("legacy","v0.13 已知类别几何"),("geometry","v0.14 深度几何评分"),
                     ("learned","v0.14 学习姿态"),("auto_old","新选点与轨迹，旧风险控制"),
                     ("auto","v0.16 自动选择")):
        g = groups[key]
        lines.append(f"| {name} | {sum(r['success'] for r in g)} | {sum(r['success'] for r in g[8:])} | "
                     f"{sum(r['damage'] for r in g)} | {sum(r['reason']=='slip' for r in g)} | "
                     f"{sum(r['duration'] for r in g)/len(g):.2f} |")
    lines += [
        "",
        "旧几何使用单物体窗口、已知类别和固定高度。两个 v0.14 方案使用原始分类权重与风险控制。v0.16 假设目标为马克杯，从深度图估算杯口中心、高度和把手方向。仿真真值仅用于场景、接触和传感器模拟及评估。新旧方案同时改变了候选姿态和轨迹，不能将全部差异归因于学习。",
        "",
        "自动模式 23 次选择杯身，1 次选择杯沿，放稳数与固定杯身候选相同。当前更适合优先夹杯身。只夹把手仍不可靠，混合夹持损伤风险高。",
        "",
        "## 指定部位",
        "",
        "沿用 v0.15 标准，杯心高于 75 mm 且在抬升或搬运期间至少 3 个采样点的双指最强接触符合要求，最终还要通过原抓放判定。杯沿按局部高度至少 14 mm 乘尺寸系数判定。混合夹持要求一指接触把手，另一指接触杯身或杯沿。接触部位可随搬运改变。",
        "",
        "| 指定部位 | 固定候选 | 旧控制 | 关闭增力 | 新控制 | 新控制损伤 | 新控制滑落 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key,name in (("rim","杯沿"),("handle","只夹把手"),("bridge","把手与杯壁混合"),("body","杯身")):
        g = groups[key]
        values = [str(sum(r["confirmed"] for r in groups[key+s])) if key+s in groups else "—"
                  for s in ("_fixed","_old","_static","")]
        lines.append("| "+name+" | "+" | ".join(values)+
                     f" | {sum(r['damage'] for r in g)} | {sum(r['reason']=='slip' for r in g)} |")
    lines += [
        "",
        "前四列为 24 次中的严格成功数。固定候选按训练集平均得分选取，仍随深度定位。后三种控制使用同一学习姿态。关闭增力保留新力伺服，关闭基于延迟触觉的额外夹力。旧控制沿用风险修正与连续反馈 PPO。相同场景和动作在同一控制器下可复用结果。",
        "",
        "杯沿开启增力后滑落从 9 次降至 5 次，损伤从 3 次升至 4 次。同姿态旧控制有 14 个严格成功、8 次损伤。小样本结果尚不足以说明新控制在所有部位都更优。",
        "",
        "## 训练采样",
        "",
        "| 部位 | 尝试 | 严格成功 | 损伤 | 滑落 |",
        "|---|---:|---:|---:|---:|",
    ]
    train = [json.loads(line) for line in (ROOT/"train.jsonl").read_text().splitlines()]
    for part in ("rim","handle","bridge","body"):
        g = [r for r in train if r["part"]==part]
        counts = Counter(r["reason"] for r in g)
        lines.append(f"| {part} | {len(g)} | {sum(r['confirmed'] for r in g)} | {counts['damage']} | {counts['slip']} |")
    lines += ["", "## 逐场景记录", "", "自动选择列为动作编号。各结果列记录放稳或失败原因，指定部位以严格成功为准。",
              "", "| 种子 | 尺寸 | 旧几何 | 深度几何 | 学习姿态 | 自动选择 | 自动结果 | 杯沿 | 只夹把手 | 混合 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for i,(seed,scale) in enumerate(TEST):
        cells = [str(seed),str(scale)]
        for key in ("legacy","geometry","learned","auto","rim","handle","bridge"):
            r = groups[key][i]
            if key=="auto":
                cells.append(str(r["action"]))
            cells.append("部位不符" if r["success"] and not r.get("confirmed",True) else r["reason"])
        lines.append("| "+" | ".join(cells)+" |")
    (ROOT/"README.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    report()
