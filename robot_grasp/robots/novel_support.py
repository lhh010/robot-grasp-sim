"""R5 box support-relative placement evaluator, independent of the legacy controller."""
from collections import deque
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.robots import robot_bench as bench

WINDOW = 50
DEV = tuple(range(5871000, 5871004))
HOLDOUT = tuple(range(5870100, 5870112))
CASES = ("cube_upright", "tall_upright", "tall_side", "tall_off_goal",
         "tall_airborne", "tall_unreleased")
ARMS = ("panda", "so101")


@dataclass(frozen=True)
class Box:
    half: tuple[float, float, float]
    # Local axes/signs permitted to point along world +Z.
    faces: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class Cylinder:
    radius: float
    half_height: float


CUBE = Box((.02, .02, .02), ((0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)))
TALL = Box((.016, .020, .031), ((2, 1),))


def projected_half_height(half, rotation):
    return float(np.abs(np.asarray(rotation).reshape(3, 3)[2]) @ half)


def pose_metrics(center, rotation, box, desk_z):
    r = np.asarray(rotation).reshape(3, 3)
    if isinstance(box,Cylinder):
        best = r[2,2]
        extent = box.radius*np.hypot(r[2,0],r[2,1])+box.half_height*abs(best)
    else:
        best = max(sign * r[2, axis] for axis, sign in box.faces)
        extent = projected_half_height(box.half,r)
    return dict(tilt_deg=float(np.degrees(np.arccos(np.clip(best, -1, 1)))),
                clearance_m=float(center[2] - extent - desk_z),
                root_z_m=float(center[2]),
                error_m=float(np.linalg.norm(center[:2] - bench.GOAL)))


def sample(m, d, *, body, geom, desk, box, fingers=()):
    if isinstance(box,Cylinder):
        kind,size = mj.mjtGeom.mjGEOM_CYLINDER,(box.radius,box.half_height)
    else:
        kind,size = mj.mjtGeom.mjGEOM_BOX,box.half
    if (m.geom_type[geom] != kind
            or int(m.geom_bodyid[geom]) != body
            or not np.allclose(m.geom_size[geom,:len(size)], size, rtol=0, atol=1e-12)
            or not np.allclose(m.geom_pos[geom], 0, rtol=0, atol=1e-12)
            or not np.allclose(m.geom_quat[geom], [1, 0, 0, 0], rtol=0, atol=1e-12)
            or m.geom_type[desk] != mj.mjtGeom.mjGEOM_BOX
            or not np.allclose(d.geom_xmat[desk], np.eye(3).ravel(), rtol=0, atol=1e-12)):
        raise ValueError("requires a matching centered primitive and horizontal box desk")
    desk_z = d.geom_xpos[desk, 2] + m.geom_size[desk, 2]
    metrics = pose_metrics(d.xpos[body], d.xmat[body], box, desk_z)
    loads = {"support_N": 0., "jaw_N": 0.}
    vec = np.empty(6)
    for j, c in enumerate(d.contact):
        a, b = map(int, c.geom)
        if b == geom:
            a, b = b, a
        if a != geom or c.efc_address < 0:
            continue
        key = "support_N" if b == desk else "jaw_N" if m.geom_bodyid[b] in fingers else None
        if key:
            mj.mj_contactForce(m, d, j, vec)
            loads[key] += float(vec[0])
    mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_XBODY, body, vec, 0)
    return dict(**metrics, **loads, speed_m_s=float(np.linalg.norm(vec[3:])),
                omega_rad_s=float(np.linalg.norm(vec[:3])))


def sample_pass(r):
    return bool(all(np.isfinite(v) for v in r.values())
                and r["tilt_deg"] <= 15 and abs(r["clearance_m"]) <= .001
                and r["support_N"] > .05 and r["jaw_N"] < .01
                and r["error_m"] < .035 and r["speed_m_s"] < .03 and r["omega_rad_s"] < .15)


def placement(rows, released):
    return bool(released and len(rows) == WINDOW and all(map(sample_pass, rows)))


def legacy_placement(r, released):
    return bool(r and released and abs(r["root_z_m"] - .020) < .005
                and r["speed_m_s"] < .03 and r["error_m"] < .035)


def fixture_control(seed, case):
    if case not in CASES:
        raise ValueError(case)
    box = CUBE if case == "cube_upright" else TALL
    rng = np.random.default_rng(seed)
    xy = bench.GOAL + rng.uniform(-.01, .01, 2)
    yaw = np.deg2rad(rng.uniform(-30, 30))
    zrot = np.array([[np.cos(yaw), -np.sin(yaw), 0],
                     [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    side = case == "tall_side"
    r = zrot @ (np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]) if side else np.eye(3))
    q = np.empty(4)
    mj.mju_mat2Quat(q, r.ravel())
    if case == "tall_off_goal":
        xy[0] += .08
    airborne = case == "tall_airborne"
    h = projected_half_height(box.half, r) + (.250 if airborne else .002)
    xml = f"""<mujoco><option timestep="{bench.DT}" cone="elliptic" impratio="5"/>
    <worldbody><geom name="desk" type="box" pos=".37 0 -.035" size=".49 .43 .035" friction=".85 .005 .0001"/>
    <body name="item"><freejoint/><geom name="item" type="box"
    size="{' '.join(map(str, box.half))}" mass=".05" friction="1.6 .01 .001" condim="4"/></body>
    </worldbody></mujoco>"""
    m = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(m)
    d.qpos[:] = [*xy, h, *q]
    mj.mj_forward(m, d)
    args = dict(body=m.body("item").id, geom=m.geom("item").id, desk=m.geom("desk").id, box=box)
    initial = sample(m, d, **args)
    rows = deque(maxlen=WINDOW)
    for _ in range(WINDOW if airborne else 800):
        mj.mj_step(m, d)
        rows.append(sample(m, d, **args))
    released = case != "tall_unreleased"
    rows = list(rows)
    return dict(seed=seed, case=case, box_half_m=list(box.half), initial_qpos=[*xy, h, *q],
                initial=initial, mass_kg=float(m.body_mass[args["body"]]),
                inertia_kg_m2=m.body_inertia[args["body"]].tolist(), released=released,
                rows=rows, old=legacy_placement(rows[-1], released), new=placement(rows, released))


def state_digest(*arrays):
    h = hashlib.sha256()
    for arr in arrays:
        h.update(np.asarray(arr, dtype="<f8").tobytes())
    return h.hexdigest()


class TraceTrial(bench.Trial):
    """Trace only; no change to the original score, observations or commands."""
    def reset(self, seed, noisy=True):
        super().reset(seed, noisy)
        self.trace = hashlib.sha256()
        self.steps = 0
        self.initial_digest = state_digest(self.d.qpos, self.d.qvel, self.d.ctrl)
        self.observation = self.observe()

    def measure(self):
        super().measure()
        self.trace.update(bytes.fromhex(state_digest(self.d.qpos, self.d.qvel, self.d.ctrl)))
        self.steps += 1

    def result(self):
        return dict(score=self.score, initial=self.initial_digest,
                    final=state_digest(self.d.qpos, self.d.qvel, self.d.ctrl),
                    trace=self.trace.hexdigest(), steps=self.steps,
                    observation={k: np.asarray(v).tolist() for k, v in self.observation.items()})


class SupportTrial(TraceTrial):
    def reset(self, seed, noisy=True):
        super().reset(seed, noisy)
        self.dwell = deque(maxlen=WINDOW)

    def measure(self):
        super().measure()
        if self.phase == "retreat":
            self.dwell.append(sample(self.m, self.d, body=self.body,
                                     geom=self.m.geom("cube_geom").id, desk=self.m.geom("desk").id,
                                     box=CUBE, fingers=self.arm.fingers))


def paired(seed, arm):
    plain, observed = TraceTrial(arm, "cube"), SupportTrial(arm, "cube")
    for trial in (plain, observed):
        trial.reset(seed, True)
        for _ in trial.run():
            pass
    a, b = plain.result(), observed.result()
    rows = list(observed.dwell)
    d = observed.d
    legacy_final = dict(root_z_m=float(d.xpos[observed.body, 2]),
                        speed_m_s=float(np.linalg.norm(d.joint("cube_free").qvel[:3])),
                        error_m=float(np.linalg.norm(d.xpos[observed.body, :2] - bench.GOAL)))
    return dict(seed=seed, arm=arm, plain=a, observed=b, parity=a == b,
                rows=rows, legacy_final=legacy_final, released=observed.released,
                old=legacy_placement(legacy_final, observed.released),
                new=placement(rows, observed.released))


def summarize(data):
    return dict(controls={case: dict(n=len(rows), old=sum(r["old"] for r in rows),
                                     new=sum(r["new"] for r in rows),
                                     initial_clearance_range_m=[min(r["initial"]["clearance_m"] for r in rows),
                                                                max(r["initial"]["clearance_m"] for r in rows)])
                          for case in CASES if (rows := [r for r in data["controls"] if r["case"] == case])},
                arms={arm: dict(n=len(rows), parity=sum(r["parity"] for r in rows),
                               old_placement=sum(r["old"] for r in rows), new_placement=sum(r["new"] for r in rows),
                               legacy_success=sum(r["plain"]["score"]["success"] for r in rows),
                               new_and_legacy_success=sum(r["new"] and r["plain"]["score"]["success"] for r in rows),
                               collisions=sum(r["plain"]["score"]["collision"] for r in rows),
                               full_dwell=sum(len(r["rows"]) == WINDOW for r in rows),
                               ik=sum(r["plain"]["score"]["reason"] == "IK" for r in rows))
                      for arm in ARMS if (rows := [r for r in data["pairs"] if r["arm"] == arm])})


def integrity(data, seeds):
    assert {(r["seed"], r["case"]) for r in data["controls"]} == {(s, c) for s in seeds for c in CASES}
    assert len(data["controls"]) == len(seeds) * len(CASES)
    assert {(r["seed"], r["arm"]) for r in data["pairs"]} == {(s, a) for s in seeds for a in ARMS}
    assert len(data["pairs"]) == len(seeds) * len(ARMS)
    assert all(r["initial"]["clearance_m"] >= .00199 and len(r["rows"]) == WINDOW
               and r["new"] == (r["case"] in CASES[:2]) for r in data["controls"])
    for r in data["controls"]:
        assert all(all(np.isfinite(v) for v in row.values()) for row in r["rows"])
        assert r["old"] == legacy_placement(r["rows"][-1], r["released"])
        assert r["new"] == placement(r["rows"], r["released"])
        if r["case"] in ("tall_side", "tall_off_goal", "tall_unreleased"):
            assert all(row["support_N"] > .05 and abs(row["clearance_m"]) <= .001
                       and row["omega_rad_s"] < .15 and row["speed_m_s"] < .03 for row in r["rows"])
        if r["case"] == "tall_airborne":
            assert all(row["support_N"] == 0 and row["clearance_m"] > .001 for row in r["rows"])
    for r in data["pairs"]:
        assert r["parity"] and r["plain"] == r["observed"]
        assert r["plain"]["score"]["reason"] == "IK" or len(r["rows"]) == WINDOW
        assert all(all(np.isfinite(v) for v in row.values()) for row in r["rows"])
        assert r["released"] == r["plain"]["score"]["released"]
        assert r["old"] == legacy_placement(r["legacy_final"], r["released"])
        assert r["new"] == placement(r["rows"], r["released"])


def main():
    import argparse
    import gzip
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--split", choices=("dev", "holdout"))
    mode.add_argument("--read", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.read:
        data = json.loads(gzip.decompress(args.read.read_bytes()))
        seeds = DEV if data["split"] == "dev" else HOLDOUT
    else:
        seeds = DEV if args.split == "dev" else HOLDOUT
        data = dict(split=args.split,
                    controls=[fixture_control(s, c) for s in seeds for c in CASES],
                    pairs=[paired(s, a) for s in seeds for a in ARMS])
        (args.out / "rows.json.gz").write_bytes(gzip.compress(
            (json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode(), mtime=0))
    integrity(data, seeds)
    summary = json.dumps(summarize(data), allow_nan=False, sort_keys=True, indent=2) + "\n"
    (args.out / "summary.json").write_text(summary)
    print(summary, end="")


if __name__ == "__main__":
    main()
