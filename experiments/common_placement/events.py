"""Post-hoc contact chronology. No simulator state feeds the controller."""
import argparse
from collections import Counter
from pathlib import Path

from robot_grasp.so101 import common_placement as c


def classify(run):
    info = run["intervention"]
    carry_end = info["planned"]["carry"]
    stop = (info["abort"] or {}).get("step")
    alarm = info["alarm"]["first"]
    limit = min(stop or float("inf"), info["planned"]["place"] + 1)
    events = run["telemetry"]["events"]

    def event(name):
        e = events.get(name)
        if e and e["step"] < limit and e["phase"] in ("carry", "place"):
            return e["step"]
        return None

    move = event("relative_move5mm")
    loss = event("bilateral_loss5")
    phase = "none" if loss is None else "carry" if loss <= carry_end else "place"
    return dict(move=move, loss=loss, phase=phase,
                moved_in_carry=move is not None and move <= carry_end,
                alarm=alarm["phase"] if alarm else "none", abort=stop,
                prior_abort=stop is not None and stop <= carry_end,
                move_to_loss_ms=2*(loss-move) if move and loss else None,
                loss_to_abort_ms=2*(stop-loss) if loss and stop else None,
                strict=c.p.bounds.strict(run))


def analyze(root, schedule):
    cases = []
    for row, args in zip(c.a.shards(root), schedule, strict=True):
        if tuple(row["args"]) != args:
            raise ValueError("case mismatch")
        if row["results"].get("guard", {}).get("status") != "admitted":
            cases.append(dict(args=args, rejected=True))
            continue
        cases.append(dict(args=args, **classify(c.a.run_of(row, "guard"))))
    groups = {}
    for mass in sorted({x["args"][-1] for x in cases}):
        rows = [x for x in cases if x["args"][-1] == mass and not x.get("rejected")]
        groups[mass] = dict(n=len(rows), loss=Counter(x["phase"] for x in rows),
                            alarms=Counter(x["alarm"] for x in rows),
                            prior_abort=sum(x["prior_abort"] for x in rows),
                            prior_without_loss=sum(x["prior_abort"] and x["loss"] is None for x in rows),
                            strict=sum(x["strict"] for x in rows),
                            moved_and_strict=sum(x["moved_in_carry"] and x["strict"] for x in rows))
    return dict(groups=groups, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    result = {name: analyze(Path("experiments")/name/"holdout", module.jobs("holdout"))
              for name, module in [("narrow_guard", c.n), ("common_placement", c)]}
    options.out.parent.mkdir(parents=True, exist_ok=True)
    c.t.d.f.live.m.write(options.out, result)
