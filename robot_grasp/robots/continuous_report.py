"""Summarize paired successes, failure modes and uncertainty without Pandas."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

from robot_grasp.robots.continuous_transfer import OUT,TARGET,BUDGETS

MODES = ("v020_rule","v020_shared","v020_independent","v020_transfer",
         "source_heldout","zero","adapt_5","adapt_15","scratch_15",
         "adapt_15_open_loop","adapt_15_no_slip")


def summarize(rows):
    good = sum(r["success"] for r in rows)
    counts = Counter(r["reason"] for r in rows)
    return good,len(rows),counts["damage"],sum(r["collision"] for r in rows),counts


def paired(a,b):
    """Resample whole fixture seeds; items sharing pose error are dependent."""
    def index(seq):
        m = {(r["robot"],r["item"],r["seed"]):r for r in seq}
        if len(m)!=len(seq):
            raise ValueError("duplicate paired key")
        return m
    a,b = index(a),index(b)
    if a.keys()!=b.keys() or not a:
        raise ValueError("incomplete pairs")
    seeds = {}
    wins = losses = 0
    for key,row in a.items():
        other = b[key]
        for field in ("start","yaw","pose_error_m_deg"):
            if row[field]!=other[field]:
                raise ValueError("mismatched fixture")
        d = int(row["success"])-int(other["success"])
        wins += d==1
        losses += d==-1
        seeds.setdefault(key[2],[]).append(d)
    means = np.array([np.mean(seeds[k]) for k in sorted(seeds)])
    if len(set(map(len,seeds.values())))!=1:
        raise ValueError("unbalanced clusters")
    rng = np.random.default_rng(2026)
    ci = np.quantile(rng.choice(means,(10000,len(means))).mean(axis=1),[.025,.975])
    return wins,losses,100*(wins-losses)/len(a),ci*100


def render(rows):
    lines = ["# v0.21 跨臂连续控制：配对评测","","",
             "SO-101 使用项目的 Parallel80 仿真夹爪。成功使用 v0.20 原判据，必须完成抬升、搬运和释放；碰撞列单独记录，可与损伤重叠。旧批次的 v0.20 使用仓库保存的回放结果，新批次则用原权重实际重跑。",""]
    for split in ("legacy","fresh"):
        batch = [r for r in rows if r["split"]==split and r["robot"]==TARGET]
        groups = {m:[r for r in batch if r["mode"]==m] for m in MODES}
        lines += ["## SO-101 · "+("v0.20 原测试场景" if split=="legacy" else "新留出场景"),"",
            "| 策略 | 成功 | 损伤 | 碰撞 | IK 未解 | 未抬升 | 放置失败 |",
            "|---|---:|---:|---:|---:|---:|---:|"]
        for m,g in groups.items():
            if not g:
                continue
            ok,n,damage,collision,c = summarize(g)
            lines.append(f"| {m} | {ok}/{n} | {damage} | {collision} | {c['IK']} | {c['miss']} | {c['placement']} |")
        lines += ["","| 配对比较（前者 − 后者） | 救回 | 退步 | 差值 pp | 95% 按种子分组 bootstrap 区间 pp |",
                    "|---|---:|---:|---:|---:|"]
        for m,b in (("zero","v020_transfer"),("adapt_5","zero"),("adapt_15","zero"),
                    ("adapt_15","v020_transfer"),("adapt_15","v020_shared"),
                    ("adapt_15","v020_rule"),("adapt_15","scratch_15"),
                    ("adapt_15","adapt_15_open_loop"),("adapt_15","adapt_15_no_slip")):
            if groups[m] and groups[b]:
                w,l,d,(lo,hi) = paired(groups[m],groups[b])
                lines.append(f"| {m} vs {b} | {w} | {l} | {d:+.1f} | [{lo:+.1f}, {hi:+.1f}] |")
        lines += ["","每批 12 个场景种子，种子内物品共享位置和偏航扰动。区间仅反映场景取样，不包含换训练随机种子或换支持集的变异，也未作多重比较校正。",""]
    lines += ["## 来源臂对照（旧留出场景）","","来源臂参与预训练；以下不算零样本跨臂迁移。","",
              "| 机械臂 | 新连续策略 | v0.20 shared | v0.20 rule |",
              "|---|---:|---:|---:|"]
    for arm in ("panda","piper","ur5e","wx250s"):
        counts = []
        for m in ("source_heldout","v020_shared","v020_rule"):
            g = [r for r in rows if r["split"]=="legacy" and r["robot"]==arm and r["mode"]==m]
            counts.append(f"{sum(r['success'] for r in g)}/{len(g)}")
        lines.append(f"| {arm} | {' | '.join(counts)} |")
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    a=p.parse_args()
    scores=render(json.loads((a.out/"test.json").read_text(encoding="utf-8")))
    (a.out/"scores.md").write_text(scores,encoding="utf-8")
    print(scores)
