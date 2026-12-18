"""Render a paired holdout report with seed-clustered uncertainty."""
import argparse
import json
from pathlib import Path

import numpy as np

from robot_grasp.robots.continuous_report import paired
from robot_grasp.so101.slip_stress import RESULTS, assert_pairs


def fmt(x):
    return "—" if not len(x) else f"{np.median(x):.1f}"


def render(rows,lock):
    doses=lock["doses_N"]
    assert_pairs(rows,doses)
    s=["# v0.22 · SO-101 防滑扰动试验","","## 留出结果","",
       "| 外力 N | 策略 | 完整放置成功 | 到达扰动点 | 扰动后恢复* | 最大相对位移中位数 mm | 全程损伤 |",
       "|---:|---|---:|---:|---:|---:|---:|"]
    for d in doses:
        for m in ("guard","learned"):
            g=[r for r in rows if r["dose_N"]==d and r["mode"]==m]
            e=[r for r in g if r["eligible"]]
            s.append(f"| {d:.2f} | {m} | {sum(r['success'] for r in g)}/{len(g)} | {len(e)} | "
                     f"{sum(r['recovered'] is True for r in e)}/{len(e)} | "
                     f"{fmt([r['peak_relative_mm'] for r in e])} | {sum(r['reason']=='damage' for r in g)} |")
    s.extend(["","* 恢复：扰动点后 480 ms，物体相对夹爪的质心位移不超过 3 mm，且最后 50 ms 保持双指接触。提前终止的已扰动场景计为未恢复。位移包含旋转、变形和相对滑动的综合代理，不等同于纯切向滑移。","",
              "| 外力 N | 防滑组救回 / 变差 | 完整放置净差 | 95% 区间（百分点） |",
              "|---:|---:|---:|---:|"])
    for d in doses:
        a=[r for r in rows if r["dose_N"]==d and r["mode"]=="learned"]
        b=[r for r in rows if r["dose_N"]==d and r["mode"]=="guard"]
        win,loss,delta,(lo,hi)=paired(a,b)
        s.append(f"| {d:.2f} | {win} / {loss} | {delta:+.1f} pp | [{lo:+.1f}, {hi:+.1f}] |")
    s.extend(["","### 按物品分解（完整放置，防滑 / 仅保护）","",
              "| 物品 | "+" | ".join(f"{d:.2f} N" for d in doses)+" |",
              "|---|"+"---:|"*len(doses)])
    for item in dict.fromkeys(r["item"] for r in rows):
        columns=[]
        for d in doses:
            g=[r for r in rows if r["item"]==item and r["dose_N"]==d]
            columns.append(" / ".join(str(sum(r["success"] for r in g if r["mode"]==m))
                                       for m in ("learned","guard")))
        s.append(f"| {item} | "+" | ".join(columns)+" |")
    s.extend(["","以场景种子（8 组）为重采样单位。区间只反映这批场景的抽样误差；相同结果不证明两策略等效。",
              "各场景所有策略和剂量的触发前仿真状态、控制器状态摘要及动作均一致。未到达扰动点的试次仍计入完整放置分母，但不计入扰动后恢复分母。","",
              "## 力度校准（仅 pilot，不纳入上表）","","| 外力 N | guard 失败率（到达触发点） |","|---:|---:|"])
    for d,rate in lock["pilot_guard_failure_fraction"].items():
        s.append(f"| {float(d):.2f} | {100*rate:.0f}% |")
    return "\n".join(s)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=RESULTS)
    a=p.parse_args()
    data,lock=[json.loads((a.out/f).read_text(encoding="utf-8")) for f in ("test.json","dose_lock.json")]
    report=render(data,lock)
    (a.out/"scores.md").write_text(report,encoding="utf-8")
    print(report)
