"""Verify the PPO updates and produce the matched release-stage report."""
from collections import Counter
import json
import numpy as np
from robot_grasp.mug.mug_flex_ppo import ROOT, TEST, TRAIN, LEVELS, update, softmax
from robot_grasp.mug.mug_relief import FRESH


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def verify(train,test):
    if Counter((r["seed"],r["scale"]) for r in train)!=Counter(TRAIN*4):
        raise ValueError("incomplete training sample")
    if set(s for s,_ in TRAIN)&set(s for s,_ in TEST):
        raise ValueError("training and evaluation overlap")
    w = dict(actor=np.zeros((4,10,3)),critic=np.zeros((4,10)))
    m,v = [{k:np.zeros_like(a) for k,a in w.items()} for _ in range(2)]
    for t in range(13):
        rows = [r for r in train if r["batch"]==t] if t<12 else test
        if len(rows)!=(16 if t<12 else len(TEST)):
            raise ValueError("incomplete batch")
        for r in rows:
            if len(r["history"])!=len(r["actions"]):
                raise ValueError("missing decisions")
            for j,(k,x,a,prob) in enumerate(r["history"]):
                p = softmax(x@w["actor"][k])
                if j!=k or r["actions"][j]!=a or (t==12 and a!=int(p.argmax())):
                    raise ValueError("unexpected action")
                np.testing.assert_allclose(p[a],prob,atol=1.e-8)
        if t<12:
            update(rows,w,m,v,t)
    with np.load(ROOT/"ppo.npz") as saved:
        np.testing.assert_array_equal(saved["levels"],LEVELS)
        for key in w:
            np.testing.assert_allclose(saved[key],w[key],atol=1.e-8)


def stats(rows):
    failures = Counter(r["stage"] for r in rows if r["damage"])
    def reached(r):
        if "seen" in r:
            return "release" in r["seen"]
        return r["stage"] in ("release","retreat")
    for r in rows:
        if r["success"] and (r["damage"] or not reached(r)):
            raise ValueError("successful grasp requires undamaged release")
        if "loaded_ms" in r and r["loaded"]!=(r["loaded_ms"]>=20):
            raise ValueError("inconsistent support duration")
        if r["loaded"] and not r["raised"]:
            raise ValueError("support counted before lift")
    return dict(n=len(rows),success=sum(r["success"] for r in rows),
                through=sum(r["through"] for r in rows),raised=sum(r["raised"] for r in rows),
                loaded=sum(r["loaded"] for r in rows),
                loaded_pass=sum(r["loaded"] and r["success"] for r in rows),
                damage=sum(failures.values()),damage_stage=dict(failures),
                slip=sum(r["reason"]=="slip" for r in rows),
                release=sum(reached(r) for r in rows),
                retracted=sum(r.get("retracted",False) for r in rows) if "seen" in rows[0] else None,
                seconds=round(sum(r["duration"] for r in rows)/len(rows),3))


def main():
    train = read(ROOT/"train.jsonl")
    old = read(ROOT.parent/"threading/test.jsonl")
    new = read(ROOT/"test.jsonl")+read(ROOT/"late.jsonl")+read(ROOT/"relief.jsonl")
    names = dict(pin_ppo="v0.17 刚性附件 PPO",late="柔性固定，松爪时退出",
                 fixed="柔性固定，提前退出",ppo="柔性 PPO，提前退出",
                 fixed_relief="柔性固定，提前退出与减压",ppo_relief="柔性 PPO，提前退出与减压")
    groups = {n:[r for r in old+new if r["policy"]==n] for n in names}
    for rows in groups.values():
        if [(r["seed"],r["scale"]) for r in rows]!=TEST:
            raise ValueError("unpaired scenes")
    verify(train,groups["ppo"])
    verify(train,groups["ppo_relief"])
    data = {n:stats(g) for n,g in groups.items()}
    data["train"] = stats(train)
    extra = read(ROOT/"fresh.jsonl")
    if {s for s,_ in FRESH}&{s for s,_ in TRAIN+TEST}:
        raise ValueError("overlapping validation scenes")
    fresh = {}
    for n in ("fixed","ppo","fixed_relief","ppo_relief"):
        rows = [r for r in extra if r["policy"]==n]
        if [(r["seed"],r["scale"]) for r in rows]!=FRESH:
            raise ValueError("incomplete second evaluation")
        if n.startswith("ppo"):
            verify(train,rows)
        fresh[n] = stats(rows)
    data["fresh"] = fresh
    (ROOT/"summary.json").write_text(json.dumps(data,indent=2)+"\n")
    lines = [
        "# v0.18 柔顺操作与分阶段 PPO",
        "",
        "比较同样的 24 个直立马克杯场景，各组每场只执行一次。穿入、承重和损伤沿用 [v0.17 判据](../threading/README.md)。损伤阈值仍为每指 0.85 N 或压缩超过 8 mm。附件力与左指接触力相加。承重要求提起后有至少 20 ms 的向上把手接触力超过 0.05 N，允许累计，杯身也参与夹持。",
        "",
        "| 策略 | 穿入 | 提起仍穿入 | 承重 | 承重且放稳 | 放稳 | 损伤 | 滑落 | 平均秒数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for n,label in names.items():
        d = data[n]
        lines.append("| "+label+" | "+" | ".join(str(d[k]) for k in
            ("through","raised","loaded","loaded_pass","success","damage","slip","seconds"))+" |")
    lines += ["","## 放置与松爪","","松爪损伤率的分母仅含到达松爪阶段的场景。放置或松爪受损率则按全部 24 场计。提前退出组在下降中先卸载再收杆。已收杆表示开始松爪阶段时伸出量小于 1 mm 且触杆接触力低于 0.02 N。",
              "","| 策略 | 更早阶段损伤 | 放置损伤 | 到达松爪 | 已收杆 | 松爪损伤率 | 放置或松爪受损率 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for n,label in names.items():
        d = data[n]
        a,b = (d["damage_stage"].get(k,0) for k in ("place","release"))
        retracted = d["retracted"] if n!="pin_ppo" else "—"
        lines.append(f"| {label} | {d['damage']-a-b} | {a} | {d['release']} | {retracted} | {b}/{d['release']} | {a+b}/24 |")
    lines += ["","## 同场景比较",""]
    for n,base in (("ppo","pin_ppo"),("fixed","late"),("ppo","fixed"),("ppo_relief","ppo")):
        pairs = list(zip(groups[n],groups[base]))
        wins = sum(a["success"] and not b["success"] for a,b in pairs)
        losses = sum(b["success"] and not a["success"] for a,b in pairs)
        lines.append(f"- 「{names[n]}」对比「{names[base]}」，前者单独成功 {wins} 场，后者单独成功 {losses} 场。")
    lines += ["","## 冻结权重后的新场景复核","",
              "以下 24 个场景使用新种子 2380000–2380023，尺寸仍为 0.95 或 1.08 倍。减压是训练后的额外控制实验，仅在下降与松爪阶段，当最大指力超过 0.575 N 时增加开爪指令。约束在每步最多增加 3 个控制单位。四组均提前收杆。",
              "","| 策略 | 承重且放稳 | 放稳 | 总损伤 | 放置损伤 | 松爪损伤 / 到达 | 滑落 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for n,d in fresh.items():
        stages = d["damage_stage"]
        lines.append(f"| {names[n]} | {d['loaded_pass']} | {d['success']} | {d['damage']} | "
                     f"{stages.get('place',0)} | {stages.get('release',0)}/{d['release']} | {d['slip']} |")
    lines += ["","## 测试动作分布","","| PPO 决策 | 低档次数 | 中档次数 | 高档次数 |","|---|---:|---:|---:|"]
    for k,label in enumerate(("伸出量 mm","承重弹簧目标位移 mm","放置高度补偿 mm","松爪等待 ms")):
        counts = Counter(r["actions"][k] for r in groups["ppo"] if len(r["actions"])>k)
        lines.append("| "+label+" | "+" | ".join(f"{a:g} × {counts[i]}" for i,a in enumerate(LEVELS[k]))+" |")
    lines += ["","动作分布仅统计首批 24 场未开启额外减压的柔性 PPO 到达该决策点的样本。柔性固定组均采用中档。原装无附件的 v0.17 PPO 在首批场景放稳 20/24 次，但不执行穿入任务。两批都是同一物理模型下的仿真场景。",
              "","刚性与柔性组还改变了腕部偏移、接近开度和退出控制。评估 PPO 的收益时，应在相同硬件和相同减压设置之间比较。","",
              "[训练记录](train.jsonl) · [测试记录](test.jsonl) · [延后退出对照](late.jsonl) · [减压对照](relief.jsonl) · [新场景](fresh.jsonl) · [模型](ppo.npz) · [汇总](summary.json)"]
    (ROOT/"README.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
