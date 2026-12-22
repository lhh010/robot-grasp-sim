"""R4: hold candidate joint paths fixed while swapping obstacle geometry."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from robot_grasp.robots.robot_bench import Trial
from robot_grasp.so101 import mug_grasp_offset as offset

gap, wrist, vision, depth, base = offset.gap, offset.wrist, offset.vision, offset.depth, offset.base
CASES = tuple(c for c in gap.CASES if c.name != "left_tall")
SEEDS = {"dev": range(5711000, 5711002), "holdout": range(5710100, 5710112)}
OFFSETS = (0., *offset.OFFSETS_MM)
W = .064
GEOMETRIES = ("padded", "raw", "true")
LANES = ("stock", "optical", "oracle", "rejected_probe")


def raw_box(box):
    dims = tuple(v - depth.PAD for v in (box.upper, box.hx, box.hy))
    if min(dims) <= 0:
        raise ValueError("Invalid fitted box dimensions")
    return depth.Box(box.x, box.y, *dims, box.yaw)


def true_box(env):
    """Only in offline grading; recover the actual upright one-piece box."""
    if len(env.neighbor) != 1:
        raise ValueError("Expected one box")
    g = next(iter(env.neighbor))
    if env.m.geom_type[g] != mj.mjtGeom.mjGEOM_BOX:
        raise ValueError("Expected box collider")
    center, half = env.d.geom_xpos[g], env.m.geom_size[g]
    rotation = env.d.geom_xmat[g].reshape((3, 3))
    if not (np.allclose(rotation[:, 2], [0., 0., 1.]) and np.isclose(center[2], half[2])):
        raise ValueError("Expected an upright box starting from table height")
    return depth.Box(float(center[0]), float(center[1]), float(center[2]+half[2]),
                     float(half[0]), float(half[1]), float(np.arctan2(rotation[1, 0], rotation[0, 0])))


def pairs(env):
    """Assert the semantic pair set is identical before a geometry-only swap."""
    def label(g):
        return (env.m.body(int(env.m.geom_bodyid[g])).name, env.m.geom(g).name, int(g))
    return tuple((label(a), label(b)) for a, b in wrist.oracle_pairs(env))


def digest(path):
    h = sha256()
    for stage, q in path:
        h.update(stage.encode() + b"\0")
        h.update(np.asarray(q.shape, dtype="<i8").tobytes())
        h.update(np.asarray(q, dtype="<f8").tobytes())
    return h.hexdigest()


def candidates(probe, estimate, padded, action):
    probe.action = offset.decode(action)
    rows, paths = {}, {}
    for mm in OFFSETS:
        shift = (0., 0.) if not mm else offset.away(estimate, padded, mm)
        for yaw in wrist.CANDIDATES:
            key = f"{mm:g},{yaw:g}"
            probe.wrist_deg = yaw
            try:
                path = list(Trial.plan(probe, pick_shift=shift))
            except ValueError as ex:
                if not str(ex).startswith("IK at"):
                    raise
                rows[key] = dict(offset_mm=mm, yaw_deg=yaw, ik=str(ex))
            else:
                for _, q in path:
                    q.flags.writeable = False
                paths[key] = tuple(path)
                rows[key] = dict(offset_mm=mm, yaw_deg=yaw, shift_m=shift, path=digest(path), grade={})
    return rows, paths


def box_margin(grade):
    return min(grade["box_open_mm"], grade["box_close_mm"])


def cup_clear(row, grade):
    return not row["offset_mm"] or grade["cup_open_mm"] >= gap.CUP_MARGIN_MM


def choose(rows, source):
    for mm in OFFSETS:
        scores = {r["yaw_deg"]: box_margin(g) for r in rows.values()
                  if r["offset_mm"] == mm and (g := r.get("grade", {}).get(source)) is not None and cup_clear(r, g)}
        yaw = wrist.select(scores)
        if yaw is not None:
            return f"{mm:g},{yaw:g}"
    return None


def choose_rejected(rows):
    viable = [(-box_margin(g), r["offset_mm"], abs(r["yaw_deg"]), r["yaw_deg"], key)
              for key, r in rows.items() if (g := r.get("grade", {}).get("true")) is not None and cup_clear(r, g)]
    return min(viable)[-1] if viable else None


def grade_rows(rows, paths, scratch, label):
    for key, path in paths.items():
        rows[key]["grade"][label] = gap.check_path(scratch, path, W)


def no_run(mode, reason):
    return dict(mode=mode, attempted=False, strict_body_clean=False, reason=reason)


def run_job(job, weights):
    c, seed = job
    with patch.object(vision.prior.bench, "Trial", gap.ApproachTrial):
        env = vision.make_scene(c.scene)
    with mj.Renderer(env.m, vision.PIXELS, vision.PIXELS) as renderer:
        est, why, _, fit = depth.observe_pose_and_box(env, renderer, c, seed)
    vision.set_fixture(env, c.scene, seed)
    initial = env.initial_gap_mm()
    row = dict(case=c.name, seed=seed, initial_gap_mm=initial, start=list(env.start), yaw=env.yaw)
    if initial is not None and initial < 0:
        return dict(row, status="invalid initial overlap", lanes={k: no_run(k, "initial overlap") for k in LANES})
    if est is None:
        return dict(row, status="cup abstention", why=why, lanes={k: no_run(k, "cup abstention") for k in LANES})
    status, box = fit
    action = base.infer(base.context(base.TARGET, "mug", (est.x_m, est.y_m), est.yaw_deg), weights, "adapt_15")
    row.update(status="evaluated", sensing=status, estimate=asdict(est), action=action.tolist())
    rows, paths, chosen = {}, {}, dict.fromkeys(GEOMETRIES)
    rejected = None
    if status == "box":
        p0 = gap.scratch_fixture(box, est)
        rows, paths = candidates(p0, est, box, action)
        grade_rows(rows, paths, p0, "padded")
        chosen["padded"] = choose(rows, "padded")
        # The optical lane has already been locked before fetching raw or true geometry.
        raw = raw_box(box)
        row.update(padded_box=asdict(box), raw_box=asdict(raw))
        alternatives = [("raw", raw)]
        if env.neighbor:
            truth = true_box(env)
            row["truth_box"] = asdict(truth)
            alternatives.append(("true", truth))
        for name, geometry in alternatives:
            probe = gap.scratch_fixture(geometry, est)
            if pairs(probe) != pairs(p0):
                raise ValueError("Changed geometry pair set")
            grade_rows(rows, paths, probe, name)
            chosen[name] = choose(rows, name)
        if any(rows[k]["path"] != digest(p) for k, p in paths.items()):
            raise ValueError("Trajectory changed during grading")
        if chosen["padded"] is None and chosen["true"] is None:
            rejected = choose_rejected(rows)
    # Stock uses the identical unshifted 0-degree path when the optical scratch solved it.
    outputs, executed = {}, {}
    def lane(name, key, allowed):
        if not allowed:
            return no_run(name, "no admissible route")
        candidate = rows.get(key)
        path = paths.get(key)
        yaw, mm = (0., 0.) if candidate is None else (candidate["yaw_deg"], candidate["offset_mm"])
        signature = (yaw, mm, None if candidate is None else candidate.get("path"))
        if signature in executed:
            return dict(executed[signature], mode=name)
        r = offset.run_lane(env, c, seed, est, action, name, W, yaw, path, mm)
        r.update(candidate=key, path=None if candidate is None else candidate.get("path"),
                 damage=bool(env.damaged) if r["attempted"] else False,
                 seconds=float(env.d.time), last_phase=env.phase)
        executed[signature] = r
        return r
    outputs["stock"] = lane("stock", "0,0", True)
    outputs["optical"] = (lane("optical", "0,0", True) if status == "empty" else
                          lane("optical", chosen["padded"], chosen["padded"] is not None))
    outputs["oracle"] = (lane("oracle", "0,0", True) if not env.neighbor else
                         lane("oracle", chosen["true"], chosen["true"] is not None))
    outputs["rejected_probe"] = lane("rejected_probe", rejected, rejected is not None)
    return dict(row, candidates=rows, chosen=chosen, lanes=outputs)


def margin_band(value):
    return "negative" if value < 0 else "sub_margin" if value < wrist.MIN_MM else "passes"


def summarize(rows, split):
    expect = {(c.name, s) for c in CASES for s in SEEDS[split]}
    by = {(r["case"], r["seed"]): r for r in rows}
    if expect != set(by) or len(rows) != len(by):
        raise ValueError("Incomplete or duplicated fixture cohort")
    out = {}
    for (case, _), row in sorted(by.items()):
        data = out.setdefault(case, dict(scene=Counter(), path=Counter(), grades={}, lanes={}, first={}))
        data["scene"].update(n=1)
        data["scene"][row["status"]] += 1
        if "sensing" in row:
            data["scene"][row["sensing"]] += 1
        for candidate in row.get("candidates", {}).values():
            data["path"]["ik" if "ik" in candidate else "solved"] += 1
            for g in GEOMETRIES:
                grade = candidate.get("grade", {}).get(g)
                if grade is not None:
                    cnt = data["grades"].setdefault(g, Counter())
                    cnt[margin_band(box_margin(grade))] += 1
                    cnt["cup_gate_fails"] += not cup_clear(candidate, grade)
        for g in GEOMETRIES:
            data["scene"][g+"_route"] += row.get("chosen", {}).get(g) is not None
        for k, v in row["lanes"].items():
            c = data["lanes"].setdefault(k, Counter())
            c.update(attempted=bool(v["attempted"]), strict=bool(v["strict_body_clean"]), ik=v["reason"]=="IK",
                     obstacle=bool(v.get("neighbor")), early_mug=bool(v.get("early_mug_contact")),
                     collision=bool(v.get("collision")), damage=bool(v.get("damage")))
            if v.get("first_robot_contact"):
                f = v["first_robot_contact"]
                data["first"].setdefault(k, Counter())[f["phase"]+":"+f["body"]] += 1
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=SEEDS)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--read", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.read:
        rows = [r for file in a.read for r in read(file)]
    else:
        with np.load(base.OUT/"actors.npz", allow_pickle=False) as f:
            runner = partial(run_job, weights=dict(f))
        jobs = [(c,s) for c in CASES for s in SEEDS[a.split]]
        if a.workers == 1:
            rows = list(map(runner, jobs))
        else:
            with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
                rows = list(pool.map(runner, jobs))
        base.write_json(a.out/"rows.json", rows)
    base.write_json(a.out/"summary.json", summarize(rows, a.split))


def read(file):
    import gzip
    import json
    op = gzip.open if file.suffix == ".gz" else open
    with op(file, "rt", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    main()
