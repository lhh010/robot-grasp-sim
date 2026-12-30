"""Independent paired friction replication of fixed post-close drives."""
import json
import lzma
from pathlib import Path

from robot_grasp.so101 import rigid_drive as d

a = d.a
MODES = d.MODES
SURFACES = {"original": 1., "rough": 1.15}
SEEDS = {"dev": range(9131000, 9131002), "holdout": range(9130100, 9130112)}
OBJECTS = {
    "dev": [("box", 36, 38, 155), ("cylinder", 48, 50, 135)],
    "holdout": [("box", 36, 38, 150), ("box", 38, 40, 155), ("box", 40, 42, 155),
                ("box", 54, 56, 135), ("cylinder", 41, 43, 145), ("cylinder", 53, 55, 135)],
}


def jobs(split):
    return [(split, s, w, h, k, m) for k in SEEDS[split] for s, w, h, m in OBJECTS[split]]


class RoughTrial(d.Trial):
    def configure(self, mass, mu):
        if mu != 1.:
            raise ValueError("unexpected nominal surface")
        super().configure(mass, SURFACES["rough"])


def simulate(args):
    return {"original": a.simulate(args, d.Trial, MODES),
            "rough": a.simulate(args, RoughTrial, MODES)}


def verify_surface(run, mu):
    for name, wanted in (("box_finger", mu), ("box_desk", 1.6)):
        if run["contacts"].get(name, 0) <= 0 or run["mixed"].get(name) != wanted:
            raise ValueError("unexpected contact friction")


def case(row, args):
    left, right = row["original"], row["rough"]
    if left["decision"] != right["decision"] or left["frames"] != right["frames"]:
        raise ValueError("vision mismatch")
    result = dict(args=args)
    for name, mu in SURFACES.items():
        part = row[name]
        result[name] = d.case(part, args)
        if "guard" in result[name]:
            for mode in MODES:
                verify_surface(a.run_of(part, mode), mu)
    for mode, original in left["results"].items():
        other = right["results"][mode]
        if any(original.get(k) != other.get(k) for k in ("status", "path_hash")):
            raise ValueError("different path or gate")
    return result


def analyze(rows, expected):
    cases = [case(row, args) for row, args in zip(rows, expected, strict=True)]
    def stats(items, modes, contrasts):
        r = a.report(items, modes, contrasts, 913)
        for mode in modes:
            runs = [x[mode] for x in items if mode in x]
            for key in ("prior_abort", "carry_loss", "triggered"):
                r["totals"][mode][key] = sum(z[key] for z in runs)
        return r
    tables = {name: stats([x[name] for x in cases], MODES, d.CONTRASTS) for name in SURFACES}
    paired = {}
    for mode in MODES:
        subset = [dict(args=x["args"], **{name:x[name][mode] for name in SURFACES if mode in x[name]})
                  for x in cases]
        paired[mode] = stats(subset, tuple(SURFACES), (("rough", "original"),))
    return dict(cases=cases, surfaces=tables, paired=paired)


def collect(task):
    path, group = task
    rows = [simulate(args) for args in group]
    for row, args in zip(rows, group, strict=True):
        case(row, args)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(lzma.compress(d.c.t.d.c.canonical(rows), preset=3))
    tmp.replace(path)


def history():
    root = Path("experiments/rigid_drive/holdout")
    data = d.analyze(a.shards(root), d.jobs("holdout"))
    if json.loads(d.c.t.d.c.canonical(data)) != json.loads((root/"summary.json").read_bytes()):
        raise ValueError("alpha.54 archive drift")
    return data["total"]


if __name__ == "__main__":
    a.main(collect, jobs, analyze, history)
