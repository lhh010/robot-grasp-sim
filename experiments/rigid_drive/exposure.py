"""Post-hoc paired exposure across all accepted cases and common successes."""
import argparse
from pathlib import Path
from statistics import mean, median

from robot_grasp.so101 import rigid_drive as d


def summarize(records, modes):
    def distribution(rows, mode):
        if not rows:
            return None
        values = [row[mode]["normal_Ns"] for row in rows]
        return dict(n=len(values), mean=mean(values), median=median(values), maximum=max(values))

    admitted = [r for r in records if all(m in r for m in modes)]
    common = [r for r in admitted if all(r[m]["strict"] for m in modes)]
    return {m: dict(all_runs=distribution(admitted, m), common=distribution(common, m),
                    increased=sum(x[m]["normal_Ns"] > x[modes[0]]["normal_Ns"] for x in common),
                    higher_peak=sum(x[m]["peak"] > x[modes[0]]["peak"] for x in common))
            for m in modes}


def audit(root, module):
    records = []
    for row, args in zip(d.a.shards(root), module.jobs("holdout"), strict=True):
        outcome = module.case(row, args)
        record = dict(args=args)
        for mode in module.MODES:
            if mode not in outcome:
                continue
            r = d.a.run_of(row, mode)
            record[mode] = dict(strict=outcome[mode]["strict"], normal_Ns=r["normal_Ns"],
                                drive_Ns=r["drive_Ns"], peak=r["peak"])
        records.append(record)
    return dict(totals=summarize(records, module.MODES), cases=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    options.out.parent.mkdir(parents=True, exist_ok=True)
    d.c.t.d.f.live.m.write(options.out, audit(Path("experiments/rigid_drive/holdout"), d))
