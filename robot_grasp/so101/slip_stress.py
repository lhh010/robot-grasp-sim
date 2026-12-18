"""Paired SO-101 disturbance assay; separate calibration and kept-out seeds."""
from robot_grasp.paths import PROJECT
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.robots.continuous_control import ContinuousTrial
from robot_grasp.robots.continuous_transfer import ITEMS, OUT, TARGET, context, infer, write_json
from robot_grasp.robots.robot_bench import DT

HERE = PROJECT
RESULTS = HERE / "experiments" / "slip_stress"
PILOT = tuple(range(4400100, 4400102))
FINAL = tuple(range(4450100, 4450108))
PILOT_DOSES = (0., .20, .35, .50, .65, .80, 1.00)
MODES = ("guard", "learned")
TRIGGER_TICK = 75
PULSE_TICKS = 90
RECOVERY_TICKS = 240
STATE = mj.mjtState.mjSTATE_INTEGRATION


class StressTrial(ContinuousTrial):
    def reset(self, seed, noisy=True):
        super().reset(seed, noisy)
        self.ind = self.stable = self.applied_ticks = self.bilateral_ticks = 0
        self.trigger = self.start_rel = self.prefix = self.start_time = None
        self.peak_motion = self.end_motion = None
        self.recovered = None
        self.peak_in_window = 0.
        self.push = np.zeros(3)
        self.d.xfrc_applied[self.body] = 0.

    def relative_com(self):
        hand = self.arm.hand
        r = self.d.xmat[hand].reshape(3,3)
        return r.T@(self.d.xipos[self.body]-self.d.xpos[hand])

    def mark_prefix(self):
        state = np.empty(mj.mj_stateSize(self.m, STATE))
        mj.mj_getState(self.m,self.d,state,STATE)
        controller = np.array([self.control,self.slip_ema,self.normal_ema,self.last_gap,
                               self.gap_speed,self.stable,self.phase_updates,*self.force])
        self.prefix = sha256(state.tobytes()+controller.tobytes()).hexdigest()
        self.start_rel = self.relative_com()
        self.start_time = round(float(self.d.time), 6)
        close_axis = self.d.xmat[self.arm.hand].reshape(3,3)[:,1]
        down = np.array([0.,0.,-1.])
        tangential = down-close_axis*float(close_axis@down)
        self.push = self.dose*tangential/np.linalg.norm(tangential)
        self.trigger = self.ind
        self.peak_motion = 0.

    def closing_effort(self, grip, i):
        if (self.phase=="carry" and i==TRIGGER_TICK and self.stable>=30
                and self.d.xpos[self.body,2]>.075):
            self.mark_prefix()
        amount = None if self.trigger is None else self.ind-self.trigger
        if amount is not None and amount < PULSE_TICKS:
            self.d.xfrc_applied[self.body,:3] = self.push
            self.applied_ticks += 1
        else:
            self.d.xfrc_applied[self.body] = 0.
        # Preserve the original force guard, ramp, trace and slew limiting.
        # Both policies are guard-only until this exact, shared state.
        a = self.action
        if self.mode=="guard" or self.trigger is None:
            self.action = (*a[:3],0.)
        try:
            return super().closing_effort(grip,i)
        finally:
            self.action = a

    def measure(self):
        super().measure()
        self.ind += 1
        two = bool(min(self.force)>.015)
        self.stable = self.stable+1 if two else 0
        if self.trigger is None:
            return
        k = self.ind-self.trigger
        if k<=RECOVERY_TICKS:
            mm = 1000*float(np.linalg.norm(self.relative_com()-self.start_rel))
            self.peak_motion = max(self.peak_motion,mm)
            self.peak_in_window = max(self.peak_in_window,float(max(self.force)))
            self.bilateral_ticks += int(two)
            if k==RECOVERY_TICKS:
                self.end_motion = mm
                self.recovered = bool(mm<=3 and self.stable>=25)

    def assay(self,a,mode,dose):
        self.mode, self.dose = mode,float(dose)
        try:
            self.evaluate(a,feedback=True)
        finally:
            self.d.xfrc_applied[self.body] = 0.
        # Ineligible trials remain in the pick-and-place denominator.
        self.score.update(mode=mode,dose_N=dose,eligible=self.trigger is not None,
                          prefix=self.prefix,pulse_start_s=self.start_time,
                          pulse_axis_N=self.push.tolist(),pulse_ticks=self.applied_ticks,
                          peak_relative_mm=self.peak_motion,end_relative_mm=self.end_motion,
                          recovered=self.recovered,window_peak_N=self.peak_in_window,
                          bilateral_ticks=self.bilateral_ticks)
        return self.score


def run_item(job):
    item,seeds,doses,modes = job
    with np.load(OUT/"actors.npz",allow_pickle=False) as f:
        w=dict(f)
    e=StressTrial(TARGET,item)
    rows=[]
    for seed in seeds:
        e.reset(seed)
        o=e.observe()
        a=infer(context(TARGET,item,o["pick_xy_m"],o["yaw_deg"]),w,"adapt_15")
        for dose in doses:
            for mode in modes:
                e.reset(seed)
                rows.append(e.assay(a,mode,dose))
    print(item,len(rows),flush=True)
    return rows


def execute(seeds,doses,modes,workers):
    jobs=[(item,[seed],doses,modes) for item in ITEMS for seed in seeds]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return [r for batch in pool.map(run_item,jobs) for r in batch]


def choose_doses(rows):
    """Select moderate ~25% and hard ~55% failure, based on guard-only pilot."""
    rates={}
    for d in PILOT_DOSES:
        g=[a for a in rows if a["dose_N"]==d and a["eligible"]]
        if not g:
            raise ValueError("no eligible pilot scenes for a dose")
        rates[d] = float(np.mean([not r["success"] for r in g]))
    candidates=PILOT_DOSES[1:]
    moderate,hard = min(((l,h) for l in candidates for h in candidates if l<h),
                        key=lambda pair:(abs(rates[pair[0]]-.25)+abs(rates[pair[1]]-.55),*pair))
    return {"doses_N":[0.,moderate,hard],"pilot_guard_failure_fraction":rates,
            "pulse_ticks":PULSE_TICKS,"trigger_tick":TRIGGER_TICK,"recovery_ticks":RECOVERY_TICKS,
            "pilot_seeds":list(PILOT),"final_seeds":list(FINAL)}


def assert_pairs(rows,doses):
    table={(r["item"],r["seed"],r["dose_N"],r["mode"]):r for r in rows}
    assert len(table)==len(rows)==len(ITEMS)*len(FINAL)*len(doses)*len(MODES)
    for item in ITEMS:
        for seed in FINAL:
            group=[table[item,seed,d,m] for d in doses for m in MODES]
            assert len({(r["eligible"],r["prefix"],r["pulse_start_s"]) for r in group})==1
            assert len({tuple(r["action"]) for r in group})==1
            for r in group:
                if r["eligible"]:
                    assert r["prefix"] and 0<r["pulse_ticks"]<=PULSE_TICKS
                    assert np.isclose(np.linalg.norm(r["pulse_axis_N"]),r["dose_N"])
                else:
                    assert r["prefix"] is None and r["pulse_ticks"]==0


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("step",choices=("pilot","test","all"))
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--out",type=Path,default=RESULTS)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    if a.step in ("pilot","all"):
        pilot=execute(PILOT,PILOT_DOSES,("guard",),a.workers)
        write_json(a.out/"pilot.json",pilot)
        lock=choose_doses(pilot)
        write_json(a.out/"dose_lock.json",lock)
        print(lock,flush=True)
    if a.step in ("test","all"):
        lock=json.loads((a.out/"dose_lock.json").read_text(encoding="utf-8"))
        pilot=json.loads((a.out/"pilot.json").read_text(encoding="utf-8"))
        asserted = json.loads(json.dumps(choose_doses(pilot)))
        if lock!=asserted:
            raise ValueError("dose lock does not agree with the calibration protocol")
        doses=lock["doses_N"]
        rows=execute(FINAL,doses,MODES,a.workers)
        assert_pairs(rows,doses)
        write_json(a.out/"test.json",rows)


if __name__=="__main__":
    cli()
