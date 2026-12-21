"""Shadow replay under matched positive/negative horizontal and downward force."""
import argparse
from collections import Counter
from pathlib import Path
from random import Random

from robot_grasp.so101 import preloss_shadow as p

FORCES = {"zero": (0., 0., 0.), "down": (0., 0., -.45),
          "pos_x": (.45, 0., 0.), "neg_x": (-.45, 0., 0.)}
MODES = {"rule": None, "floor44": .44, "floor46": .46}
START, DURATION = 330, 90
SEEDS = {"dev": range(5701000, 5701003), "holdout": range(5700100, 5700112)}
REGRESSION = range(5700300, 5700312)


class Direction:
    def step_capture(self, q, qd, effort):
        push = self.d.xfrc_applied[self.body]
        push.fill(0)
        if self.phase == "carry":
            self.carry_step += 1
            if self.direction != "zero" and START <= self.carry_step < START + DURATION:
                push[:3] = FORCES[self.direction]
                self.pulse_steps += 1
                if self.pulse_tick is None:
                    self.pulse_tick = round(float(self.d.time) / .002) + 1
        super().step_capture(q, qd, effort)


class Fixed(Direction, p.Rule):
    pressure = False


class Learned(Direction, p.Actor):
    pressure = False


def job(spec):
    seed, source, local, yaw = spec
    fixed, actor = (t(p.r.ct.TARGET, "mug") for t in (Fixed, Learned))
    actor.reset(seed, True)
    pose = actor.observe()
    ctx = p.r.ct.context(p.r.ct.TARGET, "mug", pose["pick_xy_m"], pose["yaw_deg"])
    base = p.r.ct.infer(ctx, {"source": source, "actor": local}, "actor")
    a, _ = p.r.yr.adjust(ctx, "mug", base, yaw, source, local)
    rows = []
    for mode, floor in MODES.items():
        for direction, force in FORCES.items():
            env = fixed if mode == "rule" else actor
            env.direction = direction
            env.reset(seed, True)
            if mode == "rule":
                list(env.run(p.r.RULE))
            else:
                env.evaluate(p.w.command(a, floor))
            rows.append(dict(env.record(), mode=mode, direction=direction, force_N=list(force)))
    print(seed, flush=True)
    return rows


def fixture(row):
    return tuple(row[k] for k in ("start", "yaw", "pose_error_m_deg"))


def effects(by, split):
    seeds = list(SEEDS[split])
    rng = Random(580)
    draws = [rng.choices(seeds, k=len(seeds)) for _ in range(4000)]
    pairs = [((m, d), (m, "zero")) for m in MODES for d in FORCES if d != "zero"]
    pairs += [(("floor46", d), ("floor44", d)) for d in FORCES]
    out = {}
    for test, ref in pairs:
        result = {}
        for name, metric in (("strict", lambda r: bool(r["strict"])),
                             ("loss", lambda r: p.label(r)[0] is not None)):
            diff = {s: int(metric(by[(s, *test)])) - int(metric(by[(s, *ref)])) for s in seeds}
            ci = sorted(sum(diff[s] for s in sample) / len(seeds) for sample in draws)
            result[name] = dict(increased=[s for s in seeds if diff[s] > 0],
                                decreased=[s for s in seeds if diff[s] < 0],
                                delta_pp=round(100 * sum(diff.values()) / len(seeds), 2),
                                descriptive_95_pp=[round(100 * ci[i], 2) for i in (100, 3899)])
        out["/".join(test) + " vs " + "/".join(ref)] = result
    return out


def analyze(rows, split):
    want = {(s, m, d) for s in SEEDS[split] for m in MODES for d in FORCES}
    by = {(x["seed"], x["mode"], x["direction"]): x for x in rows}
    if set(by) != want or len(by) != len(rows):
        raise ValueError("Incomplete or duplicated directional factorial")
    scores, warnings = {}, {}
    groups = {k: set() for k in ("loss_before", "loss_after", "exposed_success")}
    for (seed, mode, direction), row in sorted(by.items()):
        if row["item"] != "mug" or fixture(row) != fixture(by[seed, "rule", "zero"]):
            raise ValueError("Unpaired mug fixture")
        if tuple(row["force_N"]) != FORCES[direction]:
            raise ValueError("Mismatched force")
        start, steps = row["pulse_tick"], row["pulse_steps"]
        exposed = start is not None
        if (not 0 <= steps <= DURATION or exposed != (steps > 0)
                or (exposed and (direction == "zero" or start > row["last_tick"]))):
            raise ValueError("Invalid pulse exposure")
        (loss, desk, damage), signals = p.per_case(row)
        strict, target = bool(row["strict"]), loss is not None
        after = exposed and target and loss >= start
        before = exposed and target and loss < start
        clean = exposed and strict and not target
        other = exposed and not strict and not target
        counts = scores.setdefault(direction, {}).setdefault(mode, Counter())
        counts.update(n=1, strict=strict, loss=target, damage=damage is not None,
                      collision=bool(row["collision"]), ik=row["reason"] == "IK",
                      exposed=exposed, full=steps == DURATION,
                      loss_before=before, loss_after=after, exposed_success=clean, exposed_other=other,
                      new_loss_after=after and p.label(by[seed, mode, "zero"])[0] is None)
        for key, flag in (("loss_before", before), ("loss_after", after), ("exposed_success", clean)):
            if flag:
                groups[key].add(seed)
        for delay, phases in signals.items():
            for name in p.SIGNALS:
                ts = [phase[name] for phase in phases]
                buckets = [p.bucket(t, loss, desk) for t in ts]
                timely = [v == "timely" for v in buckets]
                post_start = [a and exposed and t >= start for a, t in zip(timely, ts)]
                alert = any(t is not None for t in ts)
                c = warnings.setdefault(direction, {}).setdefault(mode, {}).setdefault(str(2 * delay), {}).setdefault(name, Counter())
                c.update(timely_any=any(timely), timely_both=all(timely),
                         post_pulse_target_timely_any=after and any(timely), post_pulse_target_timely_both=after and all(timely),
                         after_start_timely_any=after and any(post_start), after_start_timely_both=after and all(post_start),
                         success_false_any=strict and not target and alert,
                         exposed_success_false_any=clean and alert, exposed_other_false_any=other and alert,
                         after_loss_pre_desk_any="after_loss_before_desk" in buckets)
                for shift, label in zip(p.SHIFTS, buckets):
                    c[f"p{2 * shift}_{label}"] += 1
    return dict(scores=scores, warnings=warnings, unique_fixtures={k: len(v) for k, v in groups.items()},
                paired=effects(by, split))


def regression(rows):
    by = {(r["item"], r["seed"], r["mode"]): r for r in rows}
    items = p.r.ct.ITEMS
    want = {(i, s, m) for i in items for s in REGRESSION for m in ("rule", "actor")}
    if set(by) != want or len(by) != len(rows):
        raise ValueError("Incomplete or duplicated five-item regression")
    out = {}
    for (i, s, m), r in sorted(by.items()):
        if r["pulse_steps"] or fixture(r) != fixture(by[i, s, "rule"]):
            raise ValueError("Invalid ordinary pair")
        c = out.setdefault(i, {}).setdefault(m, Counter())
        c.update(n=1, success=bool(r["strict"] if i == "mug" else r["success"]),
                 damage="damage" in r["events"], collision=bool(r["collision"]), ik=r["reason"] == "IK")
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=tuple(SEEDS) + ("regression",))
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--read", nargs="+", type=Path)
    cli.add_argument("--workers", type=int, default=6)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.read:
        rows = [row for file in args.read for row in p.w.read(file)]
    else:
        model = p.r.inputs()
        if args.split == "regression":
            jobs = [("control", item, list(REGRESSION[j:j+3]), *model)
                    for item in p.r.ct.ITEMS for j in range(0, len(REGRESSION), 3)]
            rows = p.r.ct.flatten(p.job, jobs, args.workers)
        else:
            rows = p.r.ct.flatten(job, [(s, *model) for s in SEEDS[args.split]], args.workers)
        p.r.ct.write_json(args.out/"rows.json", rows)
    stats = regression(rows) if args.split == "regression" else analyze(rows, args.split)
    p.r.ct.write_json(args.out/"summary.json", stats)


if __name__ == "__main__":
    main()
