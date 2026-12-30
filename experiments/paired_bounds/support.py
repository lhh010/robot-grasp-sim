"""Post-hoc table-contact labels, never an input to the grip policy."""
from collections import Counter
import json
import lzma

from pathlib import Path

from experiments.paired_bounds.stages import stage
from robot_grasp.so101 import paired_bounds as b


def inspect():
    counts = Counter()
    for folder in b.SOURCES.values():
        root = Path("experiments")/folder/"holdout"
        for i,x in enumerate(json.loads((root/"summary.json").read_bytes())["cases"]):
            if "early" not in x or x["args"][1]!="box" or x["args"][-1]!=145:
                continue
            row = json.loads(lzma.decompress((root/f"{i:03}.xz").read_bytes()))
            if row["args"]!=x["args"]:
                raise ValueError("archive order")
            r = row["results"]["early"]["values"]["90g_mu1.0"][0]
            group = "success" if r["success"] else stage(r)
            info = r["intervention"]
            cap = info["abort"]["step"] if info["abort"] else info["planned"]["place"]+1
            col = r["telemetry"]["columns"].index("desk_N")
            samples = [p for p in r["telemetry"]["trace"] if p[1]=="place" and p[0]<cap]
            hit = next((p[0] for p in samples if p[col]>.1),None)
            label = ("no_place" if not samples else "no_hit" if hit is None else
                     "at_least_60ms" if 2*(cap-hit)>=60 else "short")
            counts[group,label] += 1
    return counts


if __name__=="__main__":
    for key,n in sorted(inspect().items()):
        print(*key,n)
