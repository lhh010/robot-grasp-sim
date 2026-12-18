"""Compare target regions at fixed grip control and score settled upright release."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import argparse
import json

import numpy as np

from robot_grasp.robots.continuous_transfer import OUT, TARGET, context, infer, write_json
from robot_grasp.so101.mug_footprint import FootprintTrial
from robot_grasp.so101.mug_upright_gate import ObservedTrial, summarize

DEV = (4900103, 4900200, 4900202, 4900205)
HOLDOUT = tuple(range(4950100, 4950112))
HANDLE = tuple(product((18, 22, 25, 28, 31), (-4, 0, 6)))
CENTER = (0, 0)


class Trial(ObservedTrial):
    h_mm=0

    def reset(self, seed, noisy=True):
        super().reset(seed, noisy)
        self.carry_final_tilt = None

    def grasp_geometry(self):
        h, yaw, xy = super().grasp_geometry()
        return h + self.h_mm / 1000., yaw, xy

    def plan(self):
        if self.shift_mm == 0:
            yield from super().plan()
            return
        a = np.deg2rad(self.estimated_yaw)
        dx,dy = self.shift_mm / 1000. * np.array([np.cos(a), np.sin(a)])
        # Same grip, limits, and transfer timing as v0.26, with a fixed lower approach
        # and longer stationary close and lift for handle candidates.
        yield from super(FootprintTrial, self).plan(hover=.139, pick_lift=.139,
              pick_shift=(float(dx),float(dy)), close_s=1.35, lift_s=2.3,
              place_clearance=.007-self.h_mm/1000.)

    def measure(self):
        super().measure()
        if self.phase == "carry":
            up = self.d.xmat[self.body].reshape(3,3)[2,2]
            self.carry_final_tilt = float(np.rad2deg(np.arccos(np.clip(up,-1,1))))


def run_case(args):
    seed, variants = args
    e = Trial(TARGET, "mug")
    e.reset(seed)
    o = e.observe()
    with np.load(OUT / "actors.npz", allow_pickle=False) as f:
        a = infer(context(TARGET, "mug", o["pick_xy_m"], o["yaw_deg"]),dict(f),"adapt_15")
    rows = []
    for shift, dz in variants:
        e.reset(seed)
        e.shift_mm, e.h_mm = shift, dz
        r = e.assay(a, "learned", 0.)
        f = e.pre_handover
        handle = bool(f and f["steps_two_handle"] >= 24 and
                      all(q["label"] == "handle" for q in f["fingers"]))
        gate = summarize(list(e.settle), e.released)
        rows.append(dict(r, shift_mm=shift, height_mm=dz,
                         carry_last_tilt_deg=e.carry_final_tilt, footprint=f,
                         verified_bilateral_handle=handle, settled=gate,
                         clean_upright=bool(r["success"] and gate["upright_bottom_supported"]),
                         complete_handle=bool(handle and r["success"] and gate["upright_bottom_supported"])))
    return rows


def lock(rows):
    scores={}
    for opt in HANDLE:
        run=[r for r in rows if (r["shift_mm"],r["height_mm"]) == opt]
        assert len(run) == len(DEV)
        passes=sum(r["complete_handle"] for r in run)
        if passes:
            scores[opt]=(passes, -sum(r["reason"]=="damage" for r in run),-abs(opt[1]),-opt[0])
    return list(max(scores,key=scores.get)) if scores else None


def diagnostic_geometry(rows):
    # This geometry is audited for contact transfer, not promoted as a policy.
    counts = {}
    for opt in HANDLE:
        g = [r for r in rows if (r["shift_mm"], r["height_mm"]) == opt]
        contacts = sum(r["verified_bilateral_handle"] for r in g)
        if contacts:
            counts[opt] = (contacts, -sum(r["reason"] == "damage" for r in g), -abs(opt[1]), -opt[0])
    return list(max(counts, key=counts.get)) if counts else None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=("development","holdout"))
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.split=="development":
        seeds, variants=DEV,(CENTER,*HANDLE)
    else:
        dev=json.loads((args.out/"development.json").read_text(encoding="utf-8"))
        picked=json.loads((args.out/"selection.json").read_text(encoding="utf-8"))
        assert picked == {"selected": lock(dev), "diagnostic_only": diagnostic_geometry(dev)}
        variants = tuple(dict.fromkeys((CENTER, *(tuple(v) for v in picked.values() if v is not None))))
        seeds = HOLDOUT
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=[r for batch in pool.map(run_case,[(seed,variants) for seed in seeds]) for r in batch]
    write_json(args.out / (args.split+".json"), rows)
    if args.split=="development":
        write_json(args.out/"selection.json",{"selected":lock(rows), "diagnostic_only":diagnostic_geometry(rows)})


if __name__=="__main__": main()
