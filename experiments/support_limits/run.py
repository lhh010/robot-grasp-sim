"""Paired stationary, eccentric load checks at extreme positions. No robot outcomes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.box_support import run as arm
from experiments.support_limits import station
from robot_grasp.so101 import scale_region as base, region_trials as trials

ROOT = Path("experiments/support_limits")
METHODS = ("72", "88", "96", "burst", "correlated", "mismatch", "stray")


def evaluate(row, device):
    args = row["args"]
    if len(row["contacts"]) != station.STEPS or not np.allclose(
            row["pose"], station.pose(args[4]), rtol=0, atol=1e-12):
        raise ValueError("incomplete trace or pose mismatch")
    local, full = base.sensor.region_trace(row["contacts"])
    case = arm.score(dict(row, scale=local, full=full), device, station.STEPS)
    # Only for audit, never sent to the target classifier.
    contacts = np.asarray([p for step in row["contacts"][200:700] for p in step])
    if not len(contacts) or contacts[:, 2].sum() <= 0:
        raise ValueError("missing bench support")
    cop = 1000 * np.average(contacts[:, :2], weights=contacts[:, 2], axis=0)
    case["errors"] = dict(load_g=abs(float(np.mean(full[20:70])) - args[5]),
                          cop_mm=float(np.linalg.norm(cop - row["com_mm"])),
                          shift_mm=float(np.linalg.norm(np.subtract(row["local_shift_mm"],
                                                                      [args[6], 0, 0]))))
    return case


def paired_worst(cases):
    """Each geometry/mass/seed counts once across both COMs and all four offsets."""
    result = {}
    for method in METHODS:
        votes = []
        for a, b in zip(cases[::2], cases[1::2], strict=True):
            if a["args"][:-1] != b["args"][:-1] or (a["args"][-1], b["args"][-1]) != station.OFFSETS:
                raise ValueError("unmatched center-of-mass pair")
            key = f"{method}_8"
            v = a["stress"]["votes"][key] + b["stress"]["votes"][key]
            votes.append((a["args"][5], v))
        result[method] = dict(light=sum(m < 145 and all(t is True for t in v) for m, v in votes),
                              heavy_as_light=sum(m >= 145 and True in v for m, v in votes),
                              missing=sum(None in v for _, v in votes))
    return result


def summary(cases):
    totals = {s: {f"{m}_{k}": arm.counts(cases, s, m, k) for m in METHODS for k in base.OFFSETS}
              for s in base.STREAMS}
    return dict(n=len(cases), totals=totals, geometry=arm.geometry(cases),
                paired={f"{a}_to_{b}": arm.paired(cases, a, b)
                        for a, b in (("72", "96"), ("72", "burst"), ("96", "burst"))})


def gate(result):
    err = result["max_errors"]
    if not (err["load_g"] <= .1 and err["cop_mm"] <= .5 and err["shift_mm"] <= 1e-8):
        return False
    if result["accepted_faults"] or not arm.valid_scans(result["scans"]):
        return False
    if set(result["groups"]) != {"0", "4"}:
        return False
    for group in result["groups"].values():
        if set(group["totals"]) != set(base.STREAMS):
            return False
        if any(g["lost_support"]["96"] for g in group["geometry"].values()):
            return False
        for totals in group["totals"].values():
            for k in base.OFFSETS:
                if any(totals[f"{m}_{k}"]["heavy_as_light"] for m in ("96", "burst", "correlated")):
                    return False
        big = group["geometry"]["box_52x58"]
        stress = group["totals"]["stress"]
        if (big["stress"]["burst"]["light"] * 2 < big["light"] or
                stress["burst_8"]["light"] <= stress["72_8"]["light"]):
            return False
    return True


def analyze(rows, split):
    if [tuple(r["args"]) for r in rows] != station.jobs(split):
        raise ValueError("incomplete or reordered bench cohort")
    scans = arm.scans(arm.ROOT, station.SEEDS[split])
    cases = [evaluate(r, scans[str(r["args"][4])]) for r in rows]
    errors = {k: max(c["errors"][k] for c in cases) for k in cases[0]["errors"]}
    faults = sum(c[s]["readouts"][m]["light"] is not None for c in cases
                 for s in base.STREAMS for m in ("missing", "lane_fault"))
    result = dict(scans=scans, max_errors=errors, accepted_faults=faults, worst=paired_worst(cases),
                  groups={str(o): summary([c for c in cases if c["args"][6] == o])
                          for o in station.OFFSETS})
    result["passed"] = gate(result)
    return result, cases


def manifest(root):
    # Include the actual code and probes used by the previous screen, independent
    # of the earlier arm result. Pin all bench data relative to its output root.
    files = {k: v for k, v in arm.manifest(arm.ROOT).items()
             if not k.startswith("data/") or k in ("data/probe.xz", "data/perimeter.xz")}
    paths = [ROOT / "PROTOCOL.md", Path(__file__), Path(station.__file__)]
    for name, path in [(p.resolve().relative_to(Path.cwd()).as_posix(), p) for p in paths] + [
            (f"bench/{p.name}", p) for p in sorted((root / "dev").glob("*")) if p.is_file()]:
        data = path.read_bytes()
        if path.suffix != ".xz":
            data = data.replace(b"\r\n", b"\n")
        files[name] = hashlib.sha256(data).hexdigest()
    return files


def check_dev(root):
    result = json.loads((root / "dev/summary.json").read_bytes())
    if not result["passed"] or not gate(result):
        raise ValueError("bench development failed")
    if manifest(root) != json.loads((root / "frozen.json").read_bytes()):
        raise ValueError("frozen inputs changed")


def replay(root, split, verify):
    if split == "holdout":
        check_dev(root)
    folder = root / split
    rows = [r for path in sorted(folder.glob("[0-9]*.xz")) for r in trials.read_xz(path)]
    result, cases = analyze(rows, split)
    report, details = folder / "summary.json", folder / "cases.json.xz"
    if verify:
        if result != json.loads(report.read_bytes()) or cases != trials.read_xz(details):
            raise ValueError("stationary replay drift")
        if split == "dev" and result["passed"]:
            check_dev(root)
    else:
        if report.exists() or details.exists():
            raise ValueError("use a fresh output directory")
        base.write_json(report, result)
        trials.write_xz(details, cases)
        if split == "dev" and result["passed"]:
            base.write_json(root / "frozen.json", manifest(root))
    print(split, "passed", result["passed"], result["max_errors"], result["worst"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "verify"))
    parser.add_argument("--split", choices=tuple(station.SEEDS), default="dev")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=3)
    opt = parser.parse_args()
    if opt.action == "collect":
        if opt.split == "holdout":
            check_dev(opt.root)
        station.collect(opt.root, opt.split, opt.workers)
    replay(opt.root, opt.split, opt.action == "verify")


if __name__ == "__main__":
    main()
