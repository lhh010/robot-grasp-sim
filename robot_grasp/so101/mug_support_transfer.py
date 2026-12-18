"""Compare lower transfer endpoints, separating actual support from after-drop contact."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import argparse
import json

import numpy as np

from robot_grasp.robots.continuous_transfer import OUT, TARGET, context, infer, write_json
from robot_grasp.so101.mug_footprint import FootprintTrial
from robot_grasp.so101.mug_upright_gate import sample, summarize
from robot_grasp.so101.upright_mug_trial import Trial, DEV

HOLDOUT = tuple(range(4990100, 4990112))
HEIGHTS = (159, 120, 95, 75)
MODES = ((0, 159), *((31, h) for h in HEIGHTS))


class SupportedTrial(Trial):
    h_mm = 0

    def reset(self, seed, noisy=True):
        super().reset(seed, noisy)
        self.support_streak = 0
        self.bottom_while_held = False
        self.active_while_held = False
        self.first_impact = None
        self.loaded_window = False
        self.lost_streak = 0
        self.first_loss = None
        self.preopen = self.before_open = None

    def plan(self):
        if self.shift_mm == 0:
            yield from super().plan()
            return
        a = np.deg2rad(self.estimated_yaw)
        dx,dy = self.shift_mm/1000.*np.array([np.cos(a),np.sin(a)])
        yield from super(FootprintTrial,self).plan(hover=.139,pick_lift=.139,
                  pick_shift=(float(dx),float(dy)),close_s=1.35,lift_s=2.3,
                  carry_height=self.carry_mm/1000.)

    def measure(self):
        super().measure()
        if self.phase=="release" and self.preopen is None:
            self.preopen = None if self.before_open is None else dict(self.before_open)
        if self.phase not in ("carry","place"):
            return
        r = sample(self)
        held = bool(min(self.force) > .015)
        load = r["bottom"]+r["other_desk"]
        if held and self.phase=="carry":
            self.loaded_window = True
        if self.loaded_window and self.first_loss is None:
            self.lost_streak = self.lost_streak+1 if max(self.force)<.015 else 0
            if self.lost_streak==10:
                self.first_loss = round(self.d.time-.020, 3)
        if load>.05 and self.first_impact is None:
            self.first_impact = dict(phase=self.phase,t_s=round(self.d.time-.002,3),held=held,
                                     tilt_deg=r["tilt_deg"],bottom_N=r["bottom"],other_N=r["other_desk"])
        stable = held and r["tilt_deg"]<=15 and r["bottom"]>.05 and r["bottom"]>=4*r["other_desk"]
        self.support_streak = self.support_streak+1 if stable else 0
        self.bottom_while_held |= self.support_streak>=10
        self.active_while_held |= held and load>.05
        self.before_open = dict(r,held=held,stable_bottom=self.support_streak>=10)


def run_case(job):
    seed, modes = job
    e = SupportedTrial(TARGET,"mug")
    e.reset(seed); obs=e.observe()
    with np.load(OUT/"actors.npz",allow_pickle=False) as f:
        a=infer(context(TARGET,"mug",obs["pick_xy_m"],obs["yaw_deg"]),dict(f),"adapt_15")
    rows=[]
    for shift,h in modes:
        e.reset(seed)
        e.shift_mm,e.carry_mm=shift,h
        r=e.assay(a,"learned",0.)
        f=e.pre_handover
        handle=bool(f and f["steps_two_handle"]>=24 and all(a["label"]=="handle" for a in f["fingers"]))
        gate=summarize(list(e.settle),e.released)
        rows.append(dict(r,shift_mm=shift,carry_mm=h,first_loss_s=e.first_loss,
                    first_desk=e.first_impact,ever_desk_while_held=e.active_while_held,
                    sustained_bottom_while_held=e.bottom_while_held,before_open=e.preopen,
                    verified_handle=handle,clean_upright=bool(r["success"] and gate["upright_bottom_supported"]),
                    verified_handle_and_upright=bool(handle and r["success"] and gate["upright_bottom_supported"])))
    return rows


def diagnostic(rows):
    def rank(h):
        g=[r for r in rows if r["shift_mm"]==31 and r["carry_mm"]==h]
        assert len(g)==len(DEV)
        return (sum(r["verified_handle_and_upright"] for r in g),
                sum(r["sustained_bottom_while_held"] for r in g),
                sum(r["ever_desk_while_held"] for r in g),
                -sum(r["reason"]=="damage" for r in g),h)
    return max(HEIGHTS[1:],key=rank)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=("development","holdout"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    if args.workers<1: p.error("workers must be positive")
    args.out.mkdir(parents=True,exist_ok=True)
    f=args.out/"selection.json"
    if args.split=="development":
        seeds,modes=DEV,MODES
    else:
        d=json.loads((args.out/"development.json").read_text())
        h=json.loads(f.read_text())["diagnostic_mm"]
        assert h==diagnostic(d)
        seeds,modes=HOLDOUT,((0,159),(31,159),(31,h))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=[r for g in pool.map(run_case,[(s,modes) for s in seeds]) for r in g]
    write_json(args.out/(args.split+".json"),rows)
    if args.split=="development":write_json(f,{"diagnostic_mm":diagnostic(rows)})

if __name__=="__main__":main()
