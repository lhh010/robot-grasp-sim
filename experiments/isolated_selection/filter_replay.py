"""Post hoc: separate support filtering from clearance ranking on archived candidates."""
import json

from experiments.isolated_selection import bench, run


def replay(split):
    folder = run.ROOT / split
    cases = bench.read_xz(folder/"cases.xz")
    raw = (row for path in sorted(folder.glob("[0-9]*.xz")) for row in bench.read_xz(path))
    changed = []
    for row, case in zip(raw, cases, strict=True):
        ranked = case["modes"]["rank"]
        if row["job"] != case["job"] or ranked["extra"]:
            raise ValueError("unpaired trial")
        candidates = ranked["trace"][0]["candidates"]
        first = next((c for c in candidates if c["reason"] == "isolated"), None)
        outcome = run.score(first, row, case["audit"])
        case["modes"]["filter"] = dict(choice=first, outcome=outcome, extra=0, budget_ms=50)
        if first != ranked["choice"]:
            changed.append(row["job"])
    return dict(filtered=run.counts(cases, "filter"), switched=changed,
                checked_to_filter=run.paired(cases, "checked", "filter"),
                filter_to_rank=run.paired(cases, "filter", "rank"))


if __name__ == "__main__":
    print(json.dumps({split: replay(split) for split in ("dev", "holdout")}, indent=2))
