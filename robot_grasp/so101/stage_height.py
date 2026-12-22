"""R1b: frozen whole-plan comparison of two versus one lowered waypoint."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from robot_grasp.robots.continuous_control import decode
from robot_grasp.so101 import hover_reachability as old, jaw_only_unload as jaw

w, r = jaw.w, jaw.r
POLICIES = ("stock", "both", "phase")
CONTROLS = ("rule", "floor46")
SPLITS = ("diagnostic", "dev", "ordinary", "edge")
NOMINAL = (.159, .159)
ELIGIBLE = ("approach", "lift")


class CarryDesk:
    def reset(self, seed, noisy=False):
        super().reset(seed, noisy)
        self.carry_desk = self.carry_loaded = None

    def measure(self):
        super().measure()
        if self.phase != "carry" or self.carry_loaded is not None:
            return
        desk = self.m.geom("desk").id
        t = round(float(self.d.time), 6)
        for i, c in enumerate(self.d.contact):
            a, b = map(int, c.geom)
            if not ((a == desk and b in self.parts) or (b == desk and a in self.parts)):
                continue
            if self.carry_desk is None:
                self.carry_desk = t
            if c.efc_address >= 0:
                mj.mj_contactForce(self.m, self.d, i, self.wrench)
                if self.wrench[0] > .05 and self.carry_loaded is None:
                    self.carry_loaded = dict(t=t, normal_N=float(self.wrench[0]))

    def record(self):
        return dict(super().record(), carry_desk=self.carry_desk, carry_loaded=self.carry_loaded)


class Rule(CarryDesk, w.WindowTrial):
    pass


class Floor(CarryDesk, w.WindowContinuous):
    pass


def plan_digest(path):
    d = sha256()
    for name, q in path:
        d.update(name.encode()+b"\0")
        d.update(np.asarray(q.shape, dtype="<i8").tobytes())
        d.update(q.astype("<f8").tobytes())
    return d.hexdigest()


def checked(env, heights):
    path, failure = [], None
    solve = env.arm.solve
    start = perf_counter()

    def marked(xyz, yaw, seed):
        nonlocal failure
        try:
            return solve(xyz, yaw, seed)
        except ValueError as ex:
            if not str(ex).startswith("IK at"):
                raise
            a, d = env.arm, env.arm.ik
            q = float(d.qpos[3])
            pos = d.xpos[a.hand]+d.xmat[a.hand].reshape(3, 3)@a.tcp
            failure = dict(stage=old.PHASES[len(path)], target_m=list(map(float, xyz)),
                           yaw_deg=float(yaw), residual_mm=float(np.linalg.norm(xyz-pos)*1000),
                           joint4_rad=q, joint4_raw_upper_margin_rad=float(a.hi[3]-q),
                           joint4_solver_upper_margin_rad=float(a.hi[3]-.003-q),
                           joint4_raw_lower_margin_rad=float(q-a.lo[3]), message=str(ex))
            raise

    env.arm.solve = marked
    try:
        for block in env.plan(hover=heights[0], pick_lift=heights[1], carry_height=.159):
            path.append(block)
    except ValueError:
        if failure is None:
            raise
        path = None
    finally:
        del env.arm.solve
    return path, dict(heights_m=list(heights), failure=failure,
                      plan_sha=plan_digest(path) if path else None,
                      compute_ms=round((perf_counter()-start)*1000, 3))


def candidates(mode, first):
    if mode == "stock" or first not in ELIGIBLE:
        return
    for z in old.HEIGHTS:
        yield (z, z) if mode == "both" else (z, .159) if first == "approach" else (.159, z)


def choose(mode, lookup):
    path, nominal = lookup(NOMINAL)
    attempts = [nominal]
    if path:
        return path, attempts
    for h in candidates(mode, nominal["failure"]["stage"]):
        path, meta = lookup(h)
        attempts.append(meta)
        if path:
            return path, attempts
    return None, attempts


def case_seeds(split, edge=None):
    if split == "diagnostic":
        return {"mug": (5660103, 5660110)}
    if split == "dev":
        return {"mug": range(5671000, 5671006)}
    if split == "ordinary":
        return {i: range(5670100, 5670124 if i == "mug" else 5670112) for i in r.ct.ITEMS}
    return {"mug": tuple(p["seed"] for p in edge if p["selected"])}


def action_for(env, model):
    source, local, yaw = model
    ob = env.observe()
    ctx = r.ct.context(r.ct.TARGET, env.item, ob["pick_xy_m"], ob["yaw_deg"])
    x = r.ct.infer(ctx, {"source": source, "actor": local}, "actor")
    a, _ = r.yr.adjust(ctx, env.item, x, yaw, source, local)
    return w.command(a, .46 if env.item == "mug" else None)


def preselect(seed, env, model):
    env.reset(seed, True)
    a = action_for(env, model)
    env.action = decode(a)
    _, m = checked(env, NOMINAL)
    ob = env.observe()
    return dict(seed=seed, plan=m, pick_xy_m=ob["pick_xy_m"].tolist(), yaw_deg=float(ob["yaw_deg"]))


def screen(args):
    seeds, model = args
    env = Floor("so101", "mug")
    return [preselect(s, env, model) for s in seeds]


def edge_manifest(workers, model):
    seeds = old.corner_seeds(5672000, 256)
    with ProcessPoolExecutor(workers) as p:
        raw = [x for rows in p.map(screen, [(seeds[j:j+8], model) for j in range(0, len(seeds), 8)])
               for x in rows]
    return lock_edge(raw)


def lock_edge(raw):
    quota = Counter()
    out = []
    for x in raw:
        f = x["plan"]["failure"]
        stage = f["stage"] if f else None
        selected = stage in ELIGIBLE and quota[stage] < 8
        if selected:
            quota[stage] += 1
        out.append(dict(x, selected=selected))
    return out


def playback(env, seed, mode, action, path):
    env.reset(seed, True)

    def ready():
        if path is None:
            raise ValueError("IK at no complete candidate")
        return iter(path)

    env.plan = ready
    try:
        if mode == "rule":
            list(env.run(r.RULE))
        else:
            env.evaluate(action)
        return env.record()
    finally:
        del env.plan


def trial_rows(env, seed, control, model):
    env.reset(seed, True)
    act = action_for(env, model) if control != "rule" else None
    if act is not None:
        env.action = decode(act)
    plans, replay = {}, {}
    before = (env.d.time, env.d.qpos.copy(), env.d.qvel.copy(), env.d.ctrl.copy())

    def lookup(h):
        if h not in plans:
            plans[h] = checked(env, h)
        return plans[h]

    all_plans = {m: choose(m, lookup) for m in POLICIES}
    after = (env.d.time, env.d.qpos, env.d.qvel, env.d.ctrl)
    if not all(np.array_equal(x, y) for x, y in zip(before, after)):
        raise ValueError("Planning changed live simulation state")
    out = []
    for mode, (plan, attempts) in all_plans.items():
        sha = attempts[-1]["plan_sha"]
        if sha not in replay:
            replay[sha] = playback(env, seed, control, act, plan)
        out.append(dict(replay[sha], control=control, policy=mode, attempts=attempts,
                        selected=attempts[-1]["heights_m"] if plan else None))
    return out


def job(args):
    split, item, seeds, model = args
    out = []
    for name, cls in (("rule", Rule), ("floor46", Floor)):
        env = cls("so101", item)
        for seed in seeds:
            out.extend(trial_rows(env, seed, name, model))
    print(split, item, seeds, flush=True)
    return out


def success(row):
    return bool(row["strict"] if row["item"] == "mug" else row["success"])


def validate(stock, row):
    k = ("start", "yaw", "pose_error_m_deg", "action")
    if any(row.get(i) != stock.get(i) for i in k) or row["attempts"][0] != stock["attempts"][0]:
        raise ValueError("Unpaired condition")
    nominal = row["attempts"][0]
    failure = nominal["failure"]
    heights = [tuple(m["heights_m"]) for m in row["attempts"]]
    allowed = [NOMINAL]+(list(candidates(row["policy"], failure["stage"])) if failure else [])
    for m in row["attempts"]:
        if bool(m["plan_sha"]) == bool(m["failure"]):
            raise ValueError("Candidate plan and failure disagree")
    if (heights != allowed[:len(heights)] or any(m["plan_sha"] for m in row["attempts"][:-1])
            or (row["selected"] is None and len(heights) != len(allowed))
            or (row["selected"] is not None and row["selected"] != list(heights[-1]))
            or bool(row["selected"]) != bool(row["attempts"][-1]["plan_sha"])
            or (row["reason"] == "IK") != (row["selected"] is None)):
        raise ValueError("Wrong fallback order or early selection")
    if not failure and any(row[k] != stock[k] for k in row if k != "policy"):
        raise ValueError("Feasible stock changed")


def summarize(rows, split, edge=None):
    expected = {(item, seed, c, m) for item, seeds in case_seeds(split, edge).items() for seed in seeds
                for c in CONTROLS for m in POLICIES}
    key = lambda x: (x["item"], x["seed"], x["control"], x["policy"])
    by = {key(x): x for x in rows}
    if set(by) != expected or len(by) != len(rows):
        raise ValueError("Incomplete or duplicated split")
    out = {}
    for k in sorted(expected):
        item, seed, c, m = k
        x, b = by[k], by[item, seed, c, "stock"]
        validate(b, x)
        f = x["attempts"][0]["failure"]
        n = out.setdefault(item, {}).setdefault(c, {}).setdefault(m, Counter())
        n.update(n=1, success=success(x), eligible=bool(f and f["stage"] in ELIGIBLE),
                 retried=len(x["attempts"])>1, ik=x["reason"]=="IK",
                 recovered=b["reason"]=="IK" and x["reason"]!="IK",
                 damage="damage" in x["events"], collisions=x["collision"],
                 carry_desk=x["carry_desk"] is not None, carry_loaded=x["carry_loaded"] is not None,
                 new_harm=any(t in x["events"] and t not in b["events"] for t in ("collision", "damage")),
                 added_carry_contact=b["carry_desk"] is None and x["carry_desk"] is not None,
                 added_carry_load=b["carry_loaded"] is None and x["carry_loaded"] is not None,
                 gained=not success(b) and success(x), lost=success(b) and not success(x),
                 switched_failure=bool(f and any(a["failure"] and a["failure"]["stage"] != f["stage"]
                                                  for a in x["attempts"][1:])))
    if split in ("ordinary", "edge"):
        pairs = {}
        for item, seeds in case_seeds(split, edge).items():
            if not seeds:
                continue
            pairs[item] = {}
            for c in CONTROLS:
                pairs[item][c] = {}
                for policy in POLICIES[1:]:
                    pairs[item][c][policy] = jaw.paired_interval([
                        int(success(by[item, i, c, policy]))-int(success(by[item, i, c, "stock"]))
                        for i in seeds
                    ])
        out["paired_placement"] = pairs
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=SPLITS+("screen",))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--read", type=Path)
    p.add_argument("--edge", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.split == "screen":
        r.ct.write_json(a.out/"manifest.json", edge_manifest(a.workers, r.inputs()))
        return
    edge = w.read(a.edge) if a.edge else None
    if a.split == "edge":
        if edge is None or [x["seed"] for x in edge] != old.corner_seeds(5672000, 256) or edge != lock_edge(edge):
            p.error("edge expects the frozen planning-only --edge manifest")
    if a.read:
        rows = w.read(a.read)
    else:
        model = r.inputs()
        jobs = [(a.split, i, list(seeds[j:j+2]), model) for i, seeds in case_seeds(a.split, edge).items()
                for j in range(0, len(seeds), 2)]
        rows = r.ct.flatten(job, jobs, a.workers)
        r.ct.write_json(a.out/"rows.json", rows)
    r.ct.write_json(a.out/"summary.json", summarize(rows, a.split, edge))


if __name__ == "__main__":
    main()
