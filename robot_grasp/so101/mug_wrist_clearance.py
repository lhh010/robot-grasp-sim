"""Simulation-only SO-101 wrist-clearance benchmark (oracle obstacle geometry)."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from robot_grasp.robots.continuous_control import decode
from robot_grasp.so101 import mug_visual_body as base

# Wrist-only change: the actor, position, pre-grasp translation, and force stay fixed.
CANDIDATES = (0., -5., 5., -10., 10.)
MIN_MM = 1.0
GAPS_M = (.064, .060, .056, .052, .048, .044, .040, .036)
DISTANCE_CAP_M = .07
DEV = (5360200, 5360201)
HOLDOUT = tuple(range(5390200, 5390212))
CASES = (
    base.vision.case("clear"),
    base.vision.case("left_near", neighbor=(-63, .043, .0075, .0045, .014)),
    base.vision.case("right_near", neighbor=(63, .043, .0075, .0045, .014)),
    base.vision.case("left_tall", neighbor=(-72, .045, .008, .005, .019)),
    base.vision.case("right_tall", neighbor=(72, .045, .008, .005, .019)),
)


def select(scores, minimum=MIN_MM):
    """Smallest feasible rotation, then greatest clearance; missing is infeasible."""
    viable = [(abs(a), -v, a) for a, v in scores.items() if v is not None and v >= minimum]
    return min(viable)[2] if viable else None


class ClearanceTrial(base.BodyTrial):
    def reset(self, seed, noisy=True):
        super().reset(seed, noisy)
        self.wrist_deg = 0.
        self.first = None
        self.cached_path = None

    def grasp_geometry(self):
        h, yaw, offset = super().grasp_geometry()
        return h, yaw+self.wrist_deg, offset

    def plan(self):
        if self.cached_path is not None:
            yield from self.cached_path
        else:
            yield from super().plan()

    def measure(self):
        super().measure()
        if self.first is not None or not self.neighbor:
            return
        for i, c in enumerate(self.d.contact):
            if c.efc_address < 0:
                continue
            a, b = map(int, c.geom)
            if b in self.neighbor:
                a, b = b, a
            if a not in self.neighbor or b in self.parts or not self.m.geom_bodyid[b]:
                continue
            wrench = np.empty(6)
            mj.mj_contactForce(self.m, self.d, i, wrench)
            self.first = dict(phase=self.phase, geom=b, body=self.m.body(int(self.m.geom_bodyid[b])).name,
                              sep_mm=1000*float(c.dist), normal_N=float(wrench[0]),
                              t_s=float(self.d.time-self.m.opt.timestep))
            break


def oracle_pairs(e):
    return [(int(a), b) for a in sorted(e.neighbor) for b,w in enumerate(e.m.geom_bodyid)
            if w and b not in e.parts and b not in e.neighbor
            and ((e.m.geom_contype[a]&e.m.geom_conaffinity[b])
                 or (e.m.geom_contype[b]&e.m.geom_conaffinity[a]))]


def oracle_clearance(e, stages, pairs):
    """Test full sampled open approach/descent and a static, not dynamic, closure sweep."""
    d = mj.MjData(e.m)
    d.qpos[:] = e.d.qpos
    d.mocap_pos[:] = e.d.mocap_pos
    d.mocap_quat[:] = e.d.mocap_quat
    signs = np.asarray(e.config.signs)
    def sample(q, gap):
        d.qpos[:e.arm.n] = q
        d.qpos[e.arm.jaws] = signs*(gap/2)
        mj.mj_kinematics(e.m, d)
        return 1000*min(mj.mj_geomDistance(e.m,d,a,b,DISTANCE_CAP_M,None) for a,b in pairs)
    out = {}
    for phase, path in stages:
        if phase in ("approach","lower"):
            out[phase] = min(sample(q,.064) for q in path)
        elif phase == "close":
            out["static_close"] = min(sample(path[-1],gap) for gap in GAPS_M)
    return out


def analyze(e, action):
    if not e.neighbor:
        return {0.: {"minimum": 1000*DISTANCE_CAP_M}}, {}
    pairs = oracle_pairs(e)
    if not pairs:
        raise RuntimeError("neighbor present without collision geometry pairs")
    e.action = decode(action)
    rows, paths = {}, {}
    for delta in CANDIDATES:
        e.wrist_deg = delta
        try:
            paths[delta] = list(e.plan())
        except ValueError as exc:
            if not str(exc).startswith("IK at"):
                raise
            rows[delta] = {"minimum": None, "reason": "IK"}
            continue
        rec = oracle_clearance(e, paths[delta], pairs)
        rows[delta] = dict(rec, minimum=min(rec.values()))
    return rows, paths


def make_scene(c):
    with patch.object(base.vision.prior.bench, "Trial", ClearanceTrial):
        return base.vision.make_scene(c.scene)


def trial(e, c, seed, estimate, action, mode, delta, path):
    if delta is None:
        return dict(mode=mode, attempted=False, clean=False, reason="no clear reachable candidate")
    base.vision.set_fixture(e,c.scene,seed)
    e.visual,e.estimate,e.wrist_deg,e.cached_path = True,estimate,delta,path
    r = e.assay(action,"learned",0.)
    upright = base.summarize(list(e.settle),e.released)["upright_bottom_supported"]
    return dict(mode=mode, attempted=True, delta_deg=delta,
                clean=r["success"] and upright and not e.neighbor_contact, upright=upright,
                reason=r["reason"], collision=r["collision"], neighbor=e.neighbor_contact,
                first_robot_contact=e.first)


def run_job(job, weights):
    c,seed = job
    e = make_scene(c)
    with mj.Renderer(e.m,base.vision.PIXELS,base.vision.PIXELS) as renderer:
        obs = base.vision.run_case(e,renderer,c,seed)
    gap = e.initial_gap_mm()
    result = dict(case=c.name, seed=seed, initial_gap_mm=gap)
    if gap is not None and gap < 0.:
        return dict(result,status="invalid initial geometry")
    estimate,why = base.estimate_for("fused", obs)
    if estimate is None:
        return dict(result,status="perception abstention",reason=why)
    initial = (e.d.qpos.copy(),e.d.mocap_pos.copy(),e.d.mocap_quat.copy())
    base.vision.set_fixture(e,c.scene,seed)
    if any(not np.array_equal(a,b) for a,b in zip(initial,(e.d.qpos,e.d.mocap_pos,e.d.mocap_quat))):
        raise RuntimeError("paired fixture reset mismatch")
    e.visual,e.estimate = True,estimate
    xy,yaw = e.pick_pose()
    action = base.infer(base.context(base.TARGET,"mug",xy,yaw),weights,"adapt_15")
    scores, paths = analyze(e,action)
    chosen = select({a:r["minimum"] for a,r in scores.items()})
    args = (e,c,seed,estimate,action)
    stock = trial(*args,"stock",0.,paths.get(0.))
    guided = stock.copy() if chosen == 0. else trial(*args,"oracle",chosen,paths.get(chosen))
    guided["mode"] = "oracle"
    return dict(result,status="evaluated",camera_pose=asdict(estimate),action=action.tolist(),
                candidates=scores,stock=stock,oracle=guided,reused_identical_trial=chosen==0.)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=("development","holdout"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=2,choices=range(1,5))
    a=p.parse_args()
    seeds=DEV if a.split=="development" else HOLDOUT
    with np.load(base.OUT/"actors.npz", allow_pickle=False) as f:
        runner=partial(run_job,weights=dict(f))
    jobs=[(c,s) for c in CASES for s in seeds]
    if a.workers==1:
        rows=list(map(runner,jobs))
    else:
        with ProcessPoolExecutor(a.workers,mp_context=get_context("spawn")) as pool:
            rows=list(pool.map(runner,jobs))
    a.out.mkdir(parents=True,exist_ok=True)
    for i in range(0,len(rows),6):
        base.write_json(a.out/f"{a.split}_{i//6+1:02}.json",rows[i:i+6])
    base.write_json(a.out/f"{a.split}_protocol.json",dict(seeds=list(seeds),cases=[asdict(c) for c in CASES],
        candidates_deg=CANDIDATES,threshold_mm=MIN_MM,static_gaps_m=GAPS_M,distance_cap_m=DISTANCE_CAP_M,
        obstacle="MuJoCo box geometry oracle",pose="frozen two-view depth",actor="adapt_15",tool="Parallel80"))

if __name__=="__main__":
    main()
