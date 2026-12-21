"""Experimental SO-101 stop counterfactual; no default controller changes."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from robot_grasp.so101 import mug_loss_shadow as shadow

w = shadow.w
r = w.r
DEV = tuple(range(5651000, 5651006))
TEST = tuple(range(5650100, 5650112))
DELAYS = (0, 30)  # 2 ms ticks
ACTIONS = ("hold", "unload")


class Detector:
    """Online phase-zero twin of the v0.52 binary load shadow."""
    def __init__(self, delay):
        self.delay = delay
        self.samples = {}
        self.high = self.low = 0
        self.armed = False

    def update(self, tick, sample):
        if tick % 10 == 0:
            self.samples[tick + self.delay] = sample
        if tick not in self.samples:
            return False
        mask, stage = self.samples.pop(tick)
        self.high = self.high + 1 if mask == 3 and stage < 2 else 0
        self.armed |= self.high >= 2
        self.low = self.low + 1 if self.armed and mask == 0 else 0
        return self.low == 2


def unload(value, completed_steps):
    return value * max(0., 1. - completed_steps / 50)


class Aligned:
    def reset(self, seed, noisy=False):
        super().reset(seed, noisy)
        self.arm.step = self.step
        self.hash = sha256()
        self.detectors = {n: Detector(n) for n in DELAYS}
        self.alarms = {}
        self.sampled = []
        self.tick = self.quiet = 0
        self.stop = self.changed = self.settled = None
        self.pre = None
        self.last_effort = None
        self.travel = 0.
        self.last_joints = None

    def step(self, q, qd, effort):
        old = q + self.arm.lead * qd
        if self.stop is not None:
            q, qd = self.hold, np.zeros_like(q)
            hold = self.frozen if self.variant == "hold" else unload(self.frozen, self.tick - self.stop)
            if self.changed is None and (not np.array_equal(old, q) or effort != hold):
                self.changed = self.tick + 1
            effort = hold
        self.last_effort = float(effort)
        type(self.arm).step(self.arm, q, qd, effort)

    def measure(self):
        super().measure()
        self.tick += 1
        self.hash.update(self.d.qpos.astype("<f8").tobytes())
        self.hash.update(self.d.qvel.astype("<f8").tobytes())
        self.hash.update(self.d.ctrl.astype("<f8").tobytes())
        self.hash.update(self.phase.encode() + b"\0")
        if self.item == "mug" and self.phase in shadow.PHASE:
            p = shadow.packet(self.force, self.arm.opening(), self.phase)
            self.sampled.append((self.tick, p))
            for lag, d in self.detectors.items():
                if lag not in self.alarms and d.update(self.tick, ((p >> 12) & 3, p >> 14)):
                    self.alarms[lag] = dict(tick=self.tick, prefix=self.hash.hexdigest(),
                                            phase=self.phase, effort=self.last_effort,
                                            prior={k: self.events[k] for k in ("damage", "collision", "desk_after_air")
                                                   if k in self.events})
        if self.stop is None and self.variant != "shadow" and self.delay in self.alarms:
            self.stop = self.tick
            self.hold = self.d.qpos[:self.arm.n].copy()
            self.last_joints = self.hold.copy()
            self.frozen = self.last_effort
            self.pre = list(self.d.qpos[:self.arm.n]) + [self.arm.opening()]
        elif self.stop is not None:
            joints = self.d.qpos[:self.arm.n]
            self.travel += float(np.linalg.norm(joints - self.last_joints))
            self.last_joints = joints.copy()
            jaw = self.m.jnt_dofadr[self.m.body_jntadr[self.arm.fingers]]
            slow = np.max(np.abs(self.d.qvel[:self.arm.n])) < .05 and np.max(np.abs(self.d.qvel[jaw])) < .005
            self.quiet = self.quiet + 1 if slow else 0
            if self.quiet == 5 and self.settled is None:
                self.settled = self.tick
        # Continue all arms through the full original schedule, retaining harm.
        self.damaged = False

    def record(self):
        s = super().record()
        s["nominal_reason"] = s["reason"]
        has_damage = "damage" in self.events
        if has_damage or self.stop is not None:
            s.update(reason="damage" if has_damage else "intervened", success=False,
                     strict=False if self.item == "mug" else None)
        if self.variant == "shadow" and self.sampled:
            start = self.sampled[0][0]
            stream = [p for t, p in self.sampled]
            for lag in DELAYS:
                check = shadow.alarms(start, stream, 0, lag, False)["load"]
                actual = self.alarms.get(lag, {}).get("tick")
                if check != actual:
                    raise ValueError("Online and archived shadow disagree")
        return dict(s, alarms=self.alarms, stop=self.stop, applied=self.changed,
                    settled=self.settled, before=self.pre, travel_rad=self.travel,
                    terminal=list(self.d.qpos[:self.arm.n])+[self.arm.opening()],
                    horizon=self.tick, digest=self.hash.hexdigest())


class Rule(Aligned, w.WindowTrial):
    variant = "shadow"


class Actor(Aligned, w.WindowContinuous):
    pass


def variants(item):
    return (["rule", "actor", "floor44", "floor46",
             *(f"{a}{2 * n}" for a in ACTIONS for n in DELAYS)]
            if item == "mug" else ["rule", "actor"])


def run_job(spec):
    item, seeds, source, local, yaw = spec
    env, rule = Actor(r.ct.TARGET, item), Rule(r.ct.TARGET, item)
    rows = []
    for seed in seeds:
        rule.reset(seed, True)
        list(rule.run(r.RULE))
        rows.append(dict(rule.record(), mode="rule"))
        env.reset(seed, True)
        ob = env.observe()
        ctx = r.ct.context(r.ct.TARGET, item, ob["pick_xy_m"], ob["yaw_deg"])
        raw = r.ct.infer(ctx, {"source":source, "actor":local}, "actor")
        a, _ = r.yr.adjust(ctx, item, raw, yaw, source, local)
        for mode in variants(item)[1:]:
            env.variant, env.delay = next(((x, n) for x in ACTIONS for n in DELAYS
                                           if mode == f"{x}{2 * n}"), ("shadow", -1))
            env.reset(seed, True)
            env.evaluate(w.command(a, {"floor44":.44,"floor46":.46}.get(mode)))
            rows.append(dict(env.record(), mode=mode))
    print(item, seeds, flush=True)
    return rows


def analyze(rows, seeds, items):
    wanted = {(i, s, m) for i in items for s in seeds for m in variants(i)}
    by = {(x["item"], x["seed"], x["mode"]): x for x in rows}
    if len(rows) != len(by) or set(by) != wanted:
        raise ValueError("Incomplete or duplicate paired rows")
    out = {}
    for i, s, m in sorted(wanted):
        x, a = by[i, s, m], by[i, s, "actor"]
        if any(x[k] != a[k] for k in ("start", "yaw", "pose_error_m_deg")):
            raise ValueError("Unpaired fixture")
        e, b = x["events"], a["events"]
        active = m.startswith(ACTIONS)
        if active:
            lag = int(m[6:] if m.startswith("unload") else m[4:]) // 2
            signal = a["alarms"].get(str(lag), a["alarms"].get(lag))
            own = x["alarms"].get(str(lag), x["alarms"].get(lag))
            if signal != own or x["horizon"] != a["horizon"] or x["action"] != a["action"]:
                raise ValueError("Causal prefix, action or horizon mismatch")
            if not signal and any(x[k] != a[k] for k in ("digest", "events", "success", "terminal")):
                raise ValueError("No-alarm run diverged")
            if signal and (x["stop"] != signal["tick"] or not x["stop"] < x["applied"] <= x["horizon"]
                           or x["success"]):
                raise ValueError("Invalid intervention accounting")
        q = out.setdefault(i, {}).setdefault(m, Counter())
        t = x["stop"]
        post = lambda key: key in e and (t is not None and round(e[key]["t"]/.002) > t)
        q.update(n=1, success=bool(x["strict"] if i=="mug" else x["success"]),
                 damage="damage" in e, collision="collision" in e, desk="desk_after_air" in e,
                 stops=t is not None, false_abort=bool(t is not None and a["strict"]),
                 lost_placement=bool(a["strict"] and not x["strict"]),
                 removed_damage="damage" in b and "damage" not in e,
                 new_damage="damage" not in b and "damage" in e,
                 removed_collision="collision" in b and "collision" not in e,
                 new_collision="collision" not in b and "collision" in e,
                 post_damage=post("damage"), post_collision=post("collision"),
                 post_desk=post("desk_after_air"), ik=x["reason"]=="IK")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("dev", "test"))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--read", type=Path)
    args = p.parse_args()
    seeds, items = (DEV, ("mug",)) if args.split == "dev" else (TEST, r.ct.ITEMS)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.read:
        rows = w.read(args.read)
    else:
        inp = r.inputs()
        jobs = [(i, seeds[k:k+2], *inp) for i in items for k in range(0, len(seeds), 2)]
        rows = r.ct.flatten(run_job, jobs, args.workers)
        r.ct.write_json(args.out/"rows.json", rows)
    r.ct.write_json(args.out/"summary.json", analyze(rows, seeds, items))


if __name__ == "__main__":
    main()
