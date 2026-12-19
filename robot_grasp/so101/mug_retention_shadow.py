"""50 Hz shadow warnings; no intervention and no fixture signal in warnings."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from robot_grasp.robots.continuous_transfer import OUT, TARGET, context, infer, write_json
from robot_grasp.so101.mug_rim_contact import RimTrace
from robot_grasp.so101.mug_upright_gate import summarize

DEV = (*range(5020100,5020106), 5080108)
HOLDOUT = tuple(range(5110100,5110112))
HEIGHTS = (0,36,38,42)
LEADS = (20,50,100)
GRID = {"gap": (.08,.12,.18,.25,.35,.5,.75,1.,1.5,2.),
        "tactile": (.25,.4,.6,.8,1.,1.25,1.5,2.,2.5,3.)}


def features(history):
    """Five samples spanning 80 ms; no part, target height, or world-pose inputs."""
    if len(history) != 5:
        raise ValueError("expected five successive 50 Hz samples")
    gap0, _, _ = history[0]
    gap, _, _ = history[-1]
    slip = float(np.median([f[2] for f in history]))
    weak = float(np.median([min(f[1]) for f in history]))
    return max(0.,gap0-gap), max(slip/20., max(0.,.35-weak)/.20)


class Shadow(RimTrace):
    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self.counter = {}
        self.samples = []

    def measure(self):
        super().measure()
        if self.phase not in ("carry","place"):
            return
        i = self.counter.get(self.phase,0)
        self.counter[self.phase] = i+1
        if i%10 == 0:
            self.samples.append((self.last_frame["t_s"],self.phase,
                (1000*float(self.arm.opening()),self.force.tolist(),1000*float(self.slip_speed()))))


def episode(seed):
    trial = Shadow(TARGET,"mug")
    trial.reset(seed)
    o = trial.observe()
    with np.load(OUT/"actors.npz",allow_pickle=False) as f:
        action = infer(context(TARGET,"mug",o["pick_xy_m"],o["yaw_deg"]),dict(f),"adapt_15")
    rows = []
    for h in HEIGHTS:
        trial.reset(seed)
        trial.height = h
        s = trial.assay(action,"learned",0.)
        g = summarize(list(trial.settle),trial.released)
        e = trial.events
        loss = e.get("first_sustained_bilateral_loss")
        desk = e.get("first_loaded_desk_since_carry")
        opening = e.get("opening")
        airborne = bool(loss and (not desk or loss["t_s"]<desk["t_s"]) and
                        (not opening or loss["t_s"]<opening["t_s"]))
        # Eligibility can be decided at the beginning of carry without looking ahead.
        eligible = bool(trial.samples and min(trial.samples[0][2][1])>.015)
        ts = loss["t_s"] if airborne else None
        scores = []
        last_phase = None
        history = []
        if eligible:
            for t,phase,raw in trial.samples:
                if phase!=last_phase:
                    history=[]
                    last_phase=phase
                history=(history+[raw])[-5:]
                if len(history)==5:
                    scores.append((t,*features(history)))
        rows.append(dict(seed=seed,target_mm=h,eligible=eligible,loss_s=ts,
                         upright=bool(s["success"] and g["upright_bottom_supported"]),
                         strict_rim=bool(trial.rim and trial.rim["verified_rim"]),
                         reason=s["reason"],carry_start_s=trial.samples[0][0] if trial.samples else None,
                         scores=scores))
    return rows


def first_warning(scores, index, threshold):
    return next((t for t,*f in scores if f[index]>=threshold),None)


def leads_ms(row, alert):
    if row["loss_s"] is None or alert is None:
        return None
    return round(1000*(row["loss_s"]-alert))


def freeze(rows):
    """Maximize >=100 ms catches subject to <=10% alerts on clean dev trials."""
    clean = [r for r in rows if r["eligible"] and r["upright"]]
    assert clean
    frozen = {}
    for index,(name,grid) in enumerate(GRID.items()):
        best = (-1,0,0.)
        winner = None
        for cut in grid:
            warning = [first_warning(r["scores"],index,cut) for r in rows]
            errors = sum(a is not None and r["upright"] for r,a in zip(rows,warning))
            if errors > len(clean)//10:
                continue
            hits = sum((leads_ms(r,a) or 0)>=100 for r,a in zip(rows,warning))
            key=(hits,-errors,cut)
            if key>best:
                winner,best=cut,key
        frozen[name]=winner
    return frozen


def classify(rows, cuts):
    out=[]
    for r in rows:
        alert={name:None if cuts[name] is None else first_warning(r["scores"],i,cuts[name])
               for i,name in enumerate(GRID)}
        # Oracle-like heuristic, deliberately excluded from monitor features.
        alert["reject_42"]=r["carry_start_s"] if r["eligible"] and r["target_mm"]==42 else None
        fields={k:v for k,v in r.items() if k!="scores"}
        out.append(dict(fields,alert_s=alert,lead_ms={k:leads_ms(r,v) for k,v in alert.items()}))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=("development","holdout"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    if args.workers<1:
        p.error("workers must be positive")
    args.out.mkdir(parents=True,exist_ok=True)
    selection=args.out/"selection.json"
    if args.split=="holdout":
        cut=json.loads(selection.read_text())
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=[r for group in pool.map(episode,DEV if args.split=="development" else HOLDOUT) for r in group]
    if args.split=="development":
        cut=freeze(rows)
        write_json(selection,cut)
    write_json(args.out/(args.split+".json"),classify(rows,cut))


if __name__=="__main__":
    main()
