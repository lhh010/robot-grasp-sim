"""Inspect both-failed heavy boxes on the unchanged motion archives."""
from collections import Counter
import json
import lzma
from pathlib import Path

from robot_grasp.so101 import paired_bounds as b


def stage(r):
    alarm = r["intervention"]["alarm"]["first"]
    if r["stop"]:
        return "lift_stop"
    if alarm:
        return "alarm_"+alarm["phase"]
    return "not_released" if not r["released"] else "other"


def audit():
    results = {}
    for version,folder in b.SOURCES.items():
        root = Path("experiments")/folder/"holdout"
        cases = json.loads((root/"summary.json").read_bytes())["cases"]
        counts = Counter()
        risks = Counter()
        for i,x in enumerate(cases):
            if "stock" not in x or "early" not in x:
                continue
            if x["args"][1]!="box" or x["args"][-1]!=145 or x["stock"]["success"] or x["early"]["success"]:
                continue
            row = json.loads(lzma.decompress((root/f"{i:03}.xz").read_bytes()))
            if row["args"]!=x["args"]:
                raise ValueError("archive order")
            old,new = [row["results"][m]["values"]["90g_mu1.0"][0] for m in ("stock","early")]
            if old["success"] or new["success"]:
                raise ValueError("outcome mismatch")
            counts[stage(old)+" -> "+stage(new)] += 1
            risks["collision"] += int(new["collision"])
            risks["high"] += int(b.high(new))
        results[version] = dict(transitions=counts,early_risks=risks)
    return results


if __name__=="__main__":
    print(json.dumps(audit(),indent=2,sort_keys=True))
