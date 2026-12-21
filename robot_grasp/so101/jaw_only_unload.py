"""Paired simulated post-loss unload with and without arm hold."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import mug_loss_stop as s

w, r = s.w, s.r
DEV = tuple(range(5661000, 5661006))
TEST = tuple(range(5660100, 5660124))
DIAGNOSTIC = (5640116, 5650108)
DELAY = 30
SPLITS = ("dev", "test", "diagnostic")
RECIPES = {
    "actor": (None, "shadow"), "actor_hold": (None, "unload"), "actor_jaw": (None, "jaw"),
    "floor44": (.44, "shadow"), "floor46": (.46, "shadow"),
    "floor46_hold": (.46, "unload"), "floor46_jaw": (.46, "jaw"),
}


def cases(split):
    if split == "dev":
        return {"mug": DEV}
    if split == "diagnostic":
        return {"mug": DIAGNOSTIC}
    return {item: TEST if item == "mug" else TEST[:12] for item in r.ct.ITEMS}


def modes(item, split):
    if item != "mug":
        return ("rule", "actor")
    if split == "diagnostic":
        return ("floor44", "floor46", "floor46_hold", "floor46_jaw")
    return ("rule", *RECIPES)


class Telemetry:
    def reset(self, seed, noisy=False):
        super().reset(seed, noisy)
        self.arm_digest, self.jaw_digest = sha256(), sha256()
        self.jaw_pair = tuple(sorted(int(f) for f in self.arm.fingers))
        self.jaw_contact_frames = self.jaw_load_frames = 0
        self.jaw_peak = self.jaw_integral = 0.

    def step(self, q, qd, effort):
        if self.variant == "jaw" and self.stop is not None:
            # Same ramp and terminal jaw policy as v0.53, but no freeze of q or qd.
            j = s.unload(self.frozen, self.tick - self.stop)
            if self.changed is None and j != effort:
                self.changed = self.tick + 1
            self.last_effort = float(j)
            type(self.arm).step(self.arm, q, qd, j)
        else:
            super().step(q, qd, effort)
        self.arm_digest.update(self.d.ctrl[:self.arm.n].astype("<f8").tobytes())
        self.jaw_digest.update(self.d.ctrl[self.arm.n:].astype("<f8").tobytes())

    def measure(self):
        super().measure()
        if self.item != "mug":
            return
        listed = False
        total = 0.
        body_by_geom = self.m.geom_bodyid
        for k, c in enumerate(self.d.contact):
            if tuple(sorted((int(body_by_geom[c.geom[0]]), int(body_by_geom[c.geom[1]])))) != self.jaw_pair:
                continue
            listed = True
            mj.mj_contactForce(self.m, self.d, k, self.wrench)
            total += max(0., float(self.wrench[0]))
        self.jaw_contact_frames += listed
        self.jaw_load_frames += total > 0.
        self.jaw_peak = max(self.jaw_peak, total)
        self.jaw_integral += total * .002

    def record(self):
        return dict(super().record(), arm_digest=self.arm_digest.hexdigest(),
                    jaw_digest=self.jaw_digest.hexdigest(), jaw_frames=self.jaw_contact_frames,
                    jaw_loaded_frames=self.jaw_load_frames, jaw_max_N=self.jaw_peak,
                    jaw_Ns=self.jaw_integral)


class Actor(Telemetry, s.Actor):
    pass


class Rule(Telemetry, s.Rule):
    pass


def job(spec):
    split, item, seeds, source, local, yaw = spec
    env, rule = Actor(r.ct.TARGET, item), Rule(r.ct.TARGET, item)
    rows = []
    for seed in seeds:
        env.reset(seed, True)
        ob = env.observe()
        ctx = r.ct.context(r.ct.TARGET, item, ob["pick_xy_m"], ob["yaw_deg"])
        raw = r.ct.infer(ctx, {"source": source, "actor": local}, "actor")
        a, _ = r.yr.adjust(ctx, item, raw, yaw, source, local)
        for mode in modes(item, split):
            if mode == "rule":
                rule.reset(seed, True)
                list(rule.run(r.RULE))
                row = rule.record()
            else:
                f, env.variant = RECIPES[mode]
                env.delay = DELAY
                env.reset(seed, True)
                env.evaluate(w.command(a, f))
                row = env.record()
            rows.append(dict(row, split=split, mode=mode))
    print(split, item, seeds, flush=True)
    return rows


def alarm(row):
    data = row["alarms"]
    return data.get(str(DELAY), data.get(DELAY))


def tick(row, name):
    ev = row["events"].get(name)
    return round(ev["t"]/.002) if ev else None


def validate_pair(base, hold, jaw):
    signal = alarm(base)
    if any(a["action"] != base["action"] or a["horizon"] != base["horizon"]
           or alarm(a) != signal for a in (hold, jaw)):
        raise ValueError("Unpaired prefix or action")
    if base["arm_digest"] != jaw["arm_digest"] or hold["jaw_digest"] != jaw["jaw_digest"]:
        raise ValueError("Different post-alert command policy")
    for a in (hold, jaw):
        if signal:
            if (a["stop"] != signal["tick"] or a["applied"] is None
                    or not a["stop"] < a["applied"] <= a["horizon"] or a["success"] or a["strict"]):
                raise ValueError("Invalid intervention accounting")
            for ev, v in signal["prior"].items():
                if a["events"].get(ev) != v:
                    raise ValueError("Prior event disappeared")
        else:
            if a["stop"] is not None or any(a[k] != base[k] for k in
                    ("digest", "terminal", "events", "success", "strict")):
                raise ValueError("No-alarm run diverged")


def paired_interval(delta):
    """Exact percentile calculation for a paired, seed-resampling bootstrap."""
    n = len(delta)
    count = [sum(x == d for x in delta) for d in (-1, 0, 1)]
    pmf = np.asarray(count, dtype=float) / n
    total = np.array([1.])
    for _ in delta:
        total = np.convolve(total, pmf)
    grid = np.searchsorted(np.cumsum(total), [.025, .975]) - n
    return dict(n=n, improved=count[2], worsened=count[0], difference=sum(delta)/n,
                interval95=(grid/n).tolist())


def paired_mug(by, split):
    metrics = {"strict_success": lambda x: bool(x["strict"]),
               "no_collision": lambda x: "collision" not in x["events"],
               "no_damage": lambda x: "damage" not in x["events"]}
    pairs = [(f"{base}_{v}", base) for base in ("actor", "floor46") for v in ("hold", "jaw")]
    pairs += [(f"{base}_jaw", f"{base}_hold") for base in ("actor", "floor46")]
    out = {}
    seeds = cases(split)["mug"]
    for b, a in pairs:
        if any(("mug", seed, mode) not in by for seed in seeds for mode in (b, a)):
            continue
        out[b+"_vs_"+a] = {k: paired_interval([
            int(fn(by["mug", seed, b]))-int(fn(by["mug", seed, a])) for seed in seeds
        ]) for k, fn in metrics.items()}
    return out


def summarize(rows, split):
    expected = {(i, seed, m) for i, seeds in cases(split).items() for seed in seeds
                for m in modes(i, split)}
    by = {(x["item"], x["seed"], x["mode"]): x for x in rows}
    if set(by) != expected or len(by) != len(rows) or any(x["split"] != split for x in rows):
        raise ValueError("Missing, duplicate or wrong split")
    out = {}
    for i, seeds in cases(split).items():
        for seed in seeds:
            members = {m: by[i, seed, m] for m in modes(i, split)}
            ref = next(iter(members.values()))
            for x in members.values():
                if (x["robot"] != r.ct.TARGET or any(x[k] != ref[k] for k in
                        ("start", "yaw", "pose_error_m_deg"))):
                    raise ValueError("Unpaired fixture")
            for p in ("actor", "floor46"):
                if p+"_jaw" in members:
                    validate_pair(*(members[p+m] for m in ("", "_hold", "_jaw")))
            for m, x in members.items():
                q = out.setdefault(i, {}).setdefault(m, Counter())
                d, c, t = (tick(x, k) for k in ("damage", "collision", "desk_after_air"))
                sig = alarm(x)
                p = m.rsplit("_", 1)[0]
                a = members[p] if p in members else x
                ad, ac, at = (tick(a, k) for k in ("damage", "collision", "desk_after_air"))
                q.update(n=1, success=bool(x["strict"] if i == "mug" else x["success"]),
                         collision=c is not None, damage=d is not None, ik=x["reason"] == "IK",
                         any_harm=c is not None or d is not None, alarm=sig is not None,
                         jaw_listed=x["jaw_frames"] > 0, jaw_loaded=x["jaw_loaded_frames"] > 0,
                         stops=x["stop"] is not None, false_abort=bool(x["stop"] and a["strict"]),
                         lost_placement=bool(a["strict"] and not x["strict"]),
                         removed_damage=ad is not None and d is None, new_damage=ad is None and d is not None,
                         removed_collision=ac is not None and c is None,
                         new_collision=ac is None and c is not None,
                         desk_changed=t != at, before_desk=bool(sig and t and sig["tick"] < t))
    if split == "test":
        out["paired_mug"] = paired_mug(by, split)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=SPLITS)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--read", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.read:
        rows = w.read(a.read)
    else:
        args = r.inputs()
        jobs = [(a.split, i, seeds[n:n+2], *args)
                for i, seeds in cases(a.split).items() for n in range(0, len(seeds), 2)]
        rows = r.ct.flatten(job, jobs, a.workers)
        r.ct.write_json(a.out/"rows.json", rows)
    r.ct.write_json(a.out/"summary.json", summarize(rows, a.split))


if __name__ == "__main__":
    main()
