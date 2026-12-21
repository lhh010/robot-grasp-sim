"""Paired mixed-magnitude carry pressure and immutable pre-loss warning replay."""
import argparse
from collections import Counter
from pathlib import Path

from robot_grasp.so101 import preloss_shadow as p

MODES = ("rule", "floor44", "floor46")
CONDITIONS = ((0, 0),) + tuple((f, t) for f in (15, 30, 45) for t in (150, 330))
SEEDS = {"dev": range(5691000, 5691004), "holdout": range(5690100, 5690112)}
DURATION = 90
REGRESSION = range(5690300, 5690312)


class Pulse:
    def step_capture(self, q, qd, effort):
        force, start = self.condition
        push = self.d.xfrc_applied[self.body]
        push.fill(0)
        if self.phase == "carry":
            self.carry_step += 1
            if force and start <= self.carry_step < start + DURATION:
                push[2] = -force / 100
                self.pulse_steps += 1
                if self.pulse_tick is None:
                    self.pulse_tick = round(float(self.d.time) / .002) + 1
        # Delegate to the unchanged v0.56 capture step with v0.56 pressure disabled.
        super().step_capture(q, qd, effort)


class Rule(Pulse, p.Rule):
    pressure = False


class Actor(Pulse, p.Actor):
    pressure = False


def job(spec):
    seed, source, local, yaw = spec
    rule, actor = Rule(p.r.ct.TARGET, "mug"), Actor(p.r.ct.TARGET, "mug")
    actor.reset(seed, True)
    ob = actor.observe()
    ctx = p.r.ct.context(p.r.ct.TARGET, "mug", ob["pick_xy_m"], ob["yaw_deg"])
    a, _ = p.r.yr.adjust(ctx, "mug", p.r.ct.infer(ctx, {"source": source, "actor": local}, "actor"),
                         yaw, source, local)
    rows = []
    for mode in MODES:
        for condition in CONDITIONS:
            env = rule if mode == "rule" else actor
            env.condition = condition
            env.reset(seed, True)
            if mode == "rule":
                list(env.run(p.r.RULE))
            else:
                env.evaluate(p.w.command(a, int(mode[-2:]) / 100))
            rows.append(dict(env.record(), mode=mode, dose=condition[0], start_step=condition[1]))
    print("mixed pulse fixture", seed, flush=True)
    return rows


def key(row):
    return row["seed"], row["mode"], row["dose"], row["start_step"]


def analyze(rows, split):
    by = {key(row): row for row in rows}
    want = {(s, m, f, t) for s in SEEDS[split] for m in MODES for f, t in CONDITIONS}
    if len(by) != len(rows) or want != set(by):
        raise ValueError("Incomplete or duplicate factorial")
    summary, stats = {}, {}
    unique = {k: set() for k in ("natural_target", "exposed_target", "exposed_strict_no_target")}
    for (s, m, f, t), row in sorted(by.items()):
        zero, rule_zero = by[s, m, 0, 0], by[s, "rule", 0, 0]
        if any(row[k] != rule_zero[k] for k in ("start", "yaw", "pose_error_m_deg")):
            raise ValueError("Unpaired fixture")
        pulse, steps = row["pulse_tick"], row["pulse_steps"]
        reached = pulse is not None
        if (reached != (0 < steps <= DURATION) or not (0 <= steps <= DURATION) or
                (reached and (not f or pulse > row["last_tick"]))):
            raise ValueError("Invalid pressure record")
        (loss, desk, damage), alerts = p.per_case(row)
        strict = bool(row["strict"])
        target = loss is not None
        exposed_target = reached and target and loss >= pulse
        exposed_negative = reached and not target and strict
        exposed_other = reached and not target and not strict
        if target and not f:
            unique["natural_target"].add(s)
        if exposed_target:
            unique["exposed_target"].add(s)
        if exposed_negative:
            unique["exposed_strict_no_target"].add(s)
        c = summary.setdefault(m, {}).setdefault(f"{f}@{t}", Counter())
        c.update(n=1, strict=strict, target=target, collision=bool(row["collision"]), damage=damage is not None,
                 ik=row["reason"] == "IK", reached=reached, full=steps == DURATION, exposed_target=exposed_target,
                 exposed_strict_no_target=exposed_negative, exposed_other_no_target=exposed_other,
                 target_before_pulse=reached and target and loss < pulse,
                 new_loss=target and p.label(zero)[0] is None, new_strict_failure=zero["strict"] and not strict)
        for d, phases in alerts.items():
            for name in p.SIGNALS:
                ts = [phase[name] for phase in phases]
                labels = [p.bucket(a, loss, desk) for a in ts]
                timely = [x == "timely" for x in labels]
                since = [i and reached and a >= pulse for i, a in zip(timely, ts)]
                c = stats.setdefault(m, {}).setdefault(f"{f}@{t}", {}).setdefault(str(d * 2), {}).setdefault(name, Counter())
                any_alert = any(a is not None for a in ts)
                c.update(timely_any=any(timely), timely_both=all(timely),
                         exposed_timely_any=exposed_target and any(timely),
                         exposed_timely_both=exposed_target and all(timely),
                         since_pulse_timely_any=exposed_target and any(since),
                         since_pulse_timely_both=exposed_target and all(since),
                         strict_false_any=not target and strict and any_alert,
                         exposed_strict_false_any=exposed_negative and any_alert,
                         exposed_other_false_any=exposed_other and any_alert,
                         post_before_desk_any="after_loss_before_desk" in labels)
                for shift, result in zip(p.SHIFTS, labels):
                    c[f"{2 * shift}ms_{result}"] += 1
    return dict(scores=summary, alerts=stats, distinct_fixtures={k: len(v) for k, v in unique.items()})


def regression(rows):
    by = {(x["item"], x["seed"], x["mode"]): x for x in rows}
    want = {(i, s, m) for i in p.r.ct.ITEMS for s in REGRESSION for m in ("rule", "actor")}
    if len(by) != len(rows) or set(by) != want:
        raise ValueError("Incomplete or duplicate ordinary regression")
    scores = {}
    for (i, s, m), row in sorted(by.items()):
        matched = by[i, s, "rule"]
        if row["pulse_steps"] or any(row[k] != matched[k] for k in ("start", "yaw", "pose_error_m_deg")):
            raise ValueError("Unpaired or pressured ordinary fixture")
        c = scores.setdefault(i, {}).setdefault(m, Counter())
        c.update(n=1, strict=bool(row["strict"] if i == "mug" else row["success"]),
                 collision=bool(row["collision"]), damage="damage" in row["events"], ik=row["reason"] == "IK")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=tuple(SEEDS) + ("regression",))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--read", type=Path, nargs="+")
    parser.add_argument("--workers", type=int, default=6)
    arg = parser.parse_args()
    arg.out.mkdir(parents=True, exist_ok=True)
    if arg.read:
        rows = [x for path in arg.read for x in p.w.read(path)]
    else:
        model = p.r.inputs()
        if arg.split == "regression":
            jobs = [("control", item, list(REGRESSION[j:j+3]), *model)
                    for item in p.r.ct.ITEMS for j in range(0, len(REGRESSION), 3)]
            rows = p.r.ct.flatten(p.job, jobs, arg.workers)
        else:
            rows = p.r.ct.flatten(job, [(s, *model) for s in SEEDS[arg.split]], arg.workers)
        p.r.ct.write_json(arg.out / "rows.json", rows)
    summary = regression(rows) if arg.split == "regression" else analyze(rows, arg.split)
    p.r.ct.write_json(arg.out / "summary.json", summary)


if __name__ == "__main__":
    main()
