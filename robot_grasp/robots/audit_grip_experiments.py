"""Offline replay of archived v0.88–v0.95 reports, without writing any outputs."""
from importlib import import_module
import json
from pathlib import Path

from robot_grasp.robots import novel_force_calibration as cal

EXPERIMENTS = ("novel_force_calibration","novel_physics","early_grasp_risk","heavy_lift",
               "shear_boost","shear_channel","shear_transfer","heavy_timing")


def check(path,value):
    expected = json.loads(path.read_text(encoding="utf8"))
    if expected!=json.loads(json.dumps(value,allow_nan=False)):
        raise ValueError(f"summary mismatch: {path}")


def audit(name):
    module = import_module("robot_grasp.robots."+name)
    root = Path("experiments")/name
    if name=="early_grasp_risk":
        rows = cal.load(root/"holdout")
        summary,records = module.evaluate(rows,module.frozen())
        check(root/"summary.json",summary)
        check(root/"predictions.json",records)
        return len(records)
    total = 0
    for split in ("dev","holdout"):
        folder = root/split
        rows = cal.load(folder)
        check(folder/"summary.json",module.summarize(rows,split))
        for row in rows:
            groups = row["profiles"] if name=="heavy_lift" else row["arms"]
            for group in groups.values():
                if name=="novel_force_calibration":
                    total += len(group["runs"])
                else:
                    total += sum(map(len,group["values"].values()))
    return total


def main():
    total = 0
    for version,name in enumerate(EXPERIMENTS,88):
        count = audit(name)
        total += count
        print(f"v0.{version} {name}: {count} executions",flush=True)
    print(f"Verified {total} executions")


if __name__=="__main__":
    main()
