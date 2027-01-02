"""Paired isolation ranking and on-demand second-view benchmark."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from experiments.isolated_selection import bench, preflight
from robot_grasp.so101 import isolated_selection as policy

ROOT = Path("experiments/isolated_selection")


def physics(row):
    if len(row["items"]) != 2 or not all(
            all(item[k] == expected[k] for k in ("kind", "tag", "mass_g", "xy_mm"))
            and np.isfinite(item["actual_mm"]).all()
            for item, expected in zip(row["items"], bench.objects(row["job"]), strict=True)):
        raise ValueError("inconsistent scene metadata")
    trace = row["trace"]
    forces = np.asarray([step[0] for step in trace])
    speed = np.asarray([step[1] for step in trace])
    if (forces.shape != (100, 2, 3) or speed.shape != (100,) or
            not np.isfinite(forces).all() or not np.isfinite(speed).all()):
        raise ValueError("invalid contact trace")
    loads = forces.mean(axis=0)
    actual = []
    for front, back, other in loads:
        if other > 3:
            actual.append("stack")
        elif min(front, back) > 3:
            actual.append("seam")
        else:
            actual.append("clear")
    mass = [item["mass_g"] for item in row["items"]]
    error = float(np.max(np.abs(loads.sum(axis=1) - mass)))
    consistent = actual == [item["kind"] for item in row["items"]]
    stable = consistent and error <= 1 and speed.max() <= 5
    # A valid plate must carry essentially all the weight of the selected item.
    eligible = [bool(item["tag"] and abs(max(a, b) - item["mass_g"]) <= 3 and
                     abs(min(a, b)) <= 3 and abs(c) <= 3)
                for item, (a, b, c) in zip(row["items"], loads, strict=True)]
    return dict(stable=bool(stable), loads_g=loads.tolist(), observed=actual,
                max_speed_mm_s=float(speed.max()), balance_g=error, eligible=eligible)


def score(choice, row, audit):
    if choice is None:
        return "reject"
    matches = [i for i, obj in enumerate(row["items"]) if obj["tag"] == choice["tag"]]
    if len(matches) != 1:
        return "identity"
    i = matches[0]
    delta = np.subtract(choice["xy_mm"], row["items"][i]["actual_mm"][:2])
    if np.linalg.norm(delta) > 4:
        return "position"
    if not audit["eligible"][i]:
        reason = audit["observed"][i]
        return reason if reason != "clear" else "support"
    if not row["job"][3] + 2*abs(delta[0]) <= choice["opening_mm"] <= policy.MAX_OPEN_MM:
        return "opening"
    return "correct"


def predict(frames, mode):
    requests = []

    def read(view):
        if (not requests and view != "front") or (requests and (len(requests) > 1 or view == "front")):
            raise ValueError("view budget exceeded")
        requests.append(view)
        return frames[view]

    start = time.perf_counter_ns()
    result = policy.select(read, mode)
    elapsed = time.perf_counter_ns() - start
    if requests != [x["view"] for x in result["trace"]]:
        raise ValueError("unlogged frame access")
    return result, elapsed


def evaluate(row):
    frames = {v: bench.decode(row["frames"][v]) for v in policy.VIEWS}
    results, times = {}, {}
    for mode in policy.MODES:
        results[mode], times[mode] = predict(frames, mode)
    audit = physics(row)
    for result in results.values():
        result["outcome"] = score(result["choice"], row, audit)
        result["extra"] = len(result["trace"]) - 1
        result["budget_ms"] = 50 + result["extra"] * 300
    return dict(job=row["job"], audit=audit, modes=results), times


def counts(cases, mode):
    results = [c["modes"][mode] for c in cases]
    outcomes = Counter(r["outcome"] for r in results)
    correct, rejected = outcomes.pop("correct", 0), outcomes.pop("reject", 0)
    possible = sum(any(c["audit"]["eligible"]) for c in cases)
    return dict(n=len(cases), possible=possible, correct=correct, rejected=rejected,
                wrong=len(cases)-correct-rejected, errors=dict(outcomes),
                no_target_rejected=sum(not any(c["audit"]["eligible"]) and
                                       c["modes"][mode]["choice"] is None for c in cases),
                extra=sum(r["extra"] for r in results),
                budget_ms=sum(r["budget_ms"] for r in results))


def paired(cases, before, after):
    blocks = {}
    for case in cases:
        block = blocks.setdefault(case["job"][1], [0, 0])
        a, b = [case["modes"][mode]["outcome"] == "correct" for mode in (before, after)]
        block[0] += b and not a
        block[1] += a and not b
    delta = np.array([b[0]-b[1] for b in blocks.values()])
    draws = np.random.default_rng(998).integers(len(delta), size=(10000, len(delta)))
    gained, lost = map(sum, zip(*blocks.values()))
    return dict(gained=gained, lost=lost, interval=np.quantile(
        delta[draws].sum(axis=1), [.025, .975]).tolist())


def gate(summary):
    if summary["unstable"] or not summary["equal_budget"]:
        return False
    modes, groups = summary["totals"], summary["by_layout"]
    order, rank, active = modes["order"], modes["rank"], modes["active"]
    return (rank["correct"] > order["correct"] and rank["wrong"] < order["wrong"]
            and active["wrong"] == 0
            and active["no_target_rejected"] == active["n"] - active["possible"]
            and all(groups[k]["active"]["correct"] > groups[k]["rank"]["correct"]
                    for k in ("left", "right"))
            and 20 * (active["correct"] - modes["fixed"]["correct"]) >= active["n"])


def summarize(cases, split):
    if [tuple(c["job"]) for c in cases] != bench.jobs(split):
        raise ValueError("missing or reordered scenes")

    def totals(group):
        return {m: counts(group, m) for m in policy.MODES}

    result = dict(unstable=sum(not c["audit"]["stable"] for c in cases),
                  max_balance_g=max(c["audit"]["balance_g"] for c in cases),
                  max_speed_mm_s=max(c["audit"]["max_speed_mm_s"] for c in cases),
                  equal_budget=all(c["modes"]["active"]["extra"] == c["modes"]["fixed"]["extra"]
                                   for c in cases),
                  totals=totals(cases),
                  by_layout={k: totals([c for c in cases if c["job"][-1] == k]) for k in bench.LAYOUTS},
                  paired={a+"_to_"+b: paired(cases, a, b)
                          for a, b in (("order", "rank"), ("checked", "rank"), ("rank", "active"),
                                       ("fixed", "active"), ("order", "active"))})
    result["passed"] = result["unstable"] == 0 if split == "smoke" else gate(result)
    return result


def save(path, value):
    path.write_text(json.dumps(value, allow_nan=False, sort_keys=True, indent=2)+"\n",
                    encoding="utf-8", newline="\n")


def digest(path):
    data = path.read_bytes()
    if path.suffix != ".xz":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def manifest(root):
    frozen = {p.name: digest(p) for p in (Path(__file__), Path(policy.__file__), Path(bench.__file__),
                                         Path(preflight.__file__), ROOT/"PROTOCOL.md", ROOT/"preflight.json")}
    for split in ("smoke", "dev"):
        for path in sorted((root/split).glob("*.xz")) + [root/split/"summary.json"]:
            frozen[path.relative_to(root).as_posix()] = digest(path)
    return frozen


def check_dev(root):
    summary = json.loads((root/"dev/summary.json").read_bytes())
    if not summary["passed"] or not gate(summary):
        raise ValueError("development gate failed")
    if manifest(root) != json.loads((root/"frozen.json").read_bytes()):
        raise ValueError("frozen inputs changed")


def replay(root, split, verify):
    preflight.verify()
    if split == "holdout":
        check_dev(root)
    folder = root/split
    report, records, runtime = (folder/name for name in ("summary.json", "cases.xz", "timing_ns.json"))
    cases, timings = [], []
    for path in sorted(folder.glob("[0-9]*.xz")):
        for row in bench.read_xz(path):
            case, costs = evaluate(row)
            cases.append(case)
            timings.append(costs)
    summary = summarize(cases, split)
    if verify:
        if summary != json.loads(report.read_bytes()) or cases != bench.read_xz(records):
            raise ValueError("selection replay mismatch")
        elapsed = json.loads(runtime.read_bytes())
        if len(elapsed) != len(cases) or any(
                set(r) != set(policy.MODES) or not all(isinstance(t, int) and t > 0 for t in r.values())
                for r in elapsed):
            raise ValueError("incomplete runtime log")
        if split == "dev" and summary["passed"]:
            check_dev(root)
    else:
        if any(path.exists() for path in (report, records, runtime)):
            raise FileExistsError("use a fresh output directory")
        bench.write_xz(records, cases)
        save(runtime, timings)
        save(report, summary)
        if split == "dev" and summary["passed"]:
            save(root/"frozen.json", manifest(root))
    print(split, "passed", summary["passed"], "unstable", summary["unstable"])
    for method, stats in summary["totals"].items():
        print(method, stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "verify"))
    parser.add_argument("--split", choices=tuple(bench.SEEDS), default="dev")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=3)
    opt = parser.parse_args()
    if opt.action == "collect":
        preflight.verify()
        if opt.split == "dev":
            replay(opt.root, "smoke", True)
            if not json.loads((opt.root/"smoke/summary.json").read_bytes())["passed"]:
                raise ValueError("invalid smoke fixture")
        if opt.split == "holdout":
            check_dev(opt.root)
        bench.collect(opt.root, opt.split, opt.workers)
    replay(opt.root, opt.split, opt.action == "verify")


if __name__ == "__main__":
    main()
