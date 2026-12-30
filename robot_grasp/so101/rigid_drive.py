"""Matched fixed drive levels for rigid loads under the same placement guard."""
import lzma

import numpy as np

from robot_grasp.so101 import common_placement as c

a, g = c.a, c.g
TARGETS = {"guard": .85, "drive90": .90, "drive95": .95}
MODES = tuple(TARGETS)
CONTRASTS = tuple((mode, "guard") for mode in MODES[1:])
SEEDS = {"dev": range(9121000, 9121002), "holdout": range(9120100, 9120112)}
OBJECTS = {
    "dev": [("box", 36, 38, m) for m in (145, 150, 155)] + [("cylinder", 50, 52, 135)],
    "holdout": [("box", w, w+2, m) for w in (35, 37, 39) for m in (150, 155)]
               + [c.OBJECTS[i] for i in (3, 4, 5, 6)],
}


def jobs(split):
    return [(split, shape, w, h, seed, mass) for seed in SEEDS[split]
            for shape, w, h, mass in OBJECTS[split]]


class Trial(g.Trial):
    def measure_grip(self, obs, paths, mode):
        self.expected_high_drive = TARGETS[mode]
        return super().measure_grip(obs, paths, "guard")

    def contact_sample(self, phase):
        result = super().contact_sample(phase)
        if phase == "close" and self.steps == self.planned["close"]:
            if self.nominal != .85:
                raise ValueError("unexpected original drive")
            self.nominal = self.expected_high_drive
        return result


def verify(run, base, mode):
    info = run["intervention"]
    plan = info["planned"]
    if plan != base["intervention"]["planned"] or plan["place"]-plan["carry"] != 1150:
        raise ValueError("timing changed")
    def prefix(r):
        return [v for v in r["telemetry"]["trace"] if v[0] <= plan["close"]]
    if not run["before"] or run["before"] != base["before"] or prefix(run) != prefix(base):
        raise ValueError("different close")
    drive = np.asarray(run["drive100"])
    if drive.shape != (50, 2) or not np.allclose(drive, TARGETS[mode], rtol=0, atol=1e-9):
        raise ValueError("unexpected lift drive")
    if not run["guard"]["enabled"] or info["rule"] != base["intervention"]["rule"]:
        raise ValueError("safety rule changed")


def case(row, args):
    if tuple(row["args"]) != tuple(args):
        raise ValueError("case mismatch")
    results = row["results"]
    rec = dict(args=args, status=row["decision"]["status"])
    if not results and rec["status"] == "reject" and row["decision"]["candidate"] is None:
        return rec
    if set(results) != set(MODES):
        raise ValueError("missing arm")
    if len({(z["status"], z.get("path_hash")) for z in results.values()}) != 1:
        raise ValueError("different gate or path")
    rec["gate"] = results["guard"]["status"]
    if rec["gate"] != "admitted":
        return rec
    for mode in MODES:
        run = a.run_of(row, mode)
        verify(run, a.run_of(row, "guard"), mode)
        info = run["intervention"]
        stop = (info["abort"] or {}).get("step", float("inf"))
        loss = run["telemetry"]["events"].get("bilateral_loss5")
        hit = run["guard"]["hit"]
        if hit and (stop != hit["step"] or run["success"] or not info["alarm"]["first"].get("guard")):
            raise ValueError("guard not honored")
        rec[mode] = dict(**a.outcome(run), triggered=bool(hit),
                         carry_loss=bool(loss and loss["phase"] == "carry" and loss["step"] < stop),
                         prior_abort=stop <= info["planned"]["carry"])
    return rec


def analyze(rows, expected):
    result = a.summarize(rows, expected, case, MODES, CONTRASTS, 912)
    for mode in MODES:
        samples = [x[mode] for x in result["cases"] if mode in x]
        result["total"]["totals"][mode].update({
            k: sum(x[k] for x in samples) for k in ("prior_abort", "carry_loss", "triggered")
        })
    return result


def collect(task):
    path, inputs = task
    rows = [a.simulate(args, Trial, MODES) for args in inputs]
    for row, args in zip(rows, inputs, strict=True):
        case(row, args)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(lzma.compress(c.t.d.c.canonical(rows), preset=3))
    tmp.replace(path)


def history():
    checks = []
    for args in jobs("dev"):
        hashes = []
        for cls in (g.Trial, Trial):
            row = a.simulate(args, cls, ("guard",))
            hashes.append(a.run_of(row, "guard")["trajectory"])
        if hashes[0] != hashes[1]:
            raise ValueError("baseline drift")
        checks.append(dict(args=args, trajectory=hashes[0]))
    return checks


if __name__ == "__main__":
    a.main(collect, jobs, analyze, history)
