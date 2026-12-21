"""R3b first-warning replay on causal simulated signals; no intervention."""
import argparse
from base64 import b64decode, b64encode
from collections import Counter, deque
from pathlib import Path
from struct import Struct

import numpy as np

from robot_grasp.so101 import mug_loss_shadow as shadow

w, r = shadow.w, shadow.w.r
PHASE = shadow.PHASE
SHIFTS = (0, 5)  # 2 ms steps; two distinct 50 Hz clocks
DELAYS = (0, 10, 20, 30)
PACK = Struct("<BBHBB")  # two .01 N, gap .05 mm, speed .001 m/s, binary+phase
INVALID = 255
MODES = ("rule", "actor", "floor44", "floor46")
SIGNALS = ("phase", "one_side", "force", "gap", "slip", "combined", "both_off")
SPLITS = ("natural", "stress", "control", "dev", "diagnostic")


def seeds_items(split):
    if split == "control":
        return tuple(i for i in r.ct.ITEMS if i != "mug"), range(5680100, 5680112), MODES[:2]
    seeds = {"natural": range(5680100, 5680124), "stress": range(5680200, 5680212),
             "dev": range(5681000, 5681006), "diagnostic": (5640116,5650108)}
    return ("mug",), seeds[split], MODES


def pack(force, gap, slip, phase):
    def q(x, unit, hi):
        return min(hi, max(0, round(float(x)/unit)))
    flag = int(force[0] > .01) + 2*int(force[1] > .01) + 4*PHASE[phase]
    return PACK.pack(q(force[0],.01,255), q(force[1],.01,255), q(gap,.00005,65535),
                     INVALID if slip is None else q(slip,.001,254), flag)


class Capture:
    def reset(self, seed, noisy=False):
        super().reset(seed, noisy)
        self.capture_start = self.capture_end = self.pulse_tick = None
        self.capture = bytearray()
        self.carry_step = 0
        self.pulse_steps = 0
        self.arm.step = self.step_capture

    def step_capture(self, q, qd, effort):
        if self.pressure:
            push = self.d.xfrc_applied[self.body]
            push.fill(0.0)
            if self.phase == "carry":
                self.carry_step += 1
                if 300 <= self.carry_step < 390:
                    push[2] = -.65
                    self.pulse_steps += 1
                    if self.pulse_tick is None:
                        self.pulse_tick = round(float(self.d.time)/.002)+1
        type(self.arm).step(self.arm, q, qd, effort)

    def slip_proxy(self):
        speeds = []
        for c in self.d.contact:
            a, b = c.geom
            if b in self.parts:
                a, b = b, a
            k = c.efc_address
            if a in self.parts and int(self.m.geom_bodyid[b]) in self.arm.fingers and c.dim >= 3 and k >= 0:
                speeds.append(float(np.hypot(*self.d.efc_vel[k+1:k+3])))
        return float(np.median(speeds)) if speeds else None

    def measure(self):
        super().measure()
        if self.item != "mug" or self.phase not in PHASE:
            return
        t = round(float(self.d.time)/.002)
        self.capture_end = t
        if t % 5:
            return
        if self.capture_start is None:
            self.capture_start = t
        if t != self.capture_start+5*(len(self.capture)//PACK.size):
            raise ValueError("Missing/duplicate sensor tick")
        self.capture.extend(pack(self.force, self.arm.opening(), self.slip_proxy(), self.phase))

    def record(self):
        return dict(super().record(), tick0=self.capture_start, last_tick=self.capture_end,
                    pulse_tick=self.pulse_tick, pulse_steps=self.pulse_steps,
                    samples=b64encode(self.capture).decode("ascii"))


class Rule(Capture, w.WindowTrial):
    pass


class Actor(Capture, w.WindowContinuous):
    pass


def job(spec):
    split, item, seeds, source, local, yaw = spec
    env, rule = Actor(r.ct.TARGET,item), Rule(r.ct.TARGET,item)
    rule.pressure = env.pressure = split=="stress"
    rows=[]
    for seed in seeds:
        rule.reset(seed,True)
        list(rule.run(r.RULE))
        rows.append(dict(rule.record(),mode="rule"))
        env.reset(seed,True)
        ob = env.observe()
        ctx = r.ct.context(r.ct.TARGET,item,ob["pick_xy_m"],ob["yaw_deg"])
        a, _ = r.yr.adjust(ctx,item,r.ct.infer(ctx,{"source":source,"actor":local},"actor"),yaw,source,local)
        for mode in seeds_items(split)[2][1:]:
            env.reset(seed,True)
            env.evaluate(w.command(a,{"floor44":.44,"floor46":.46}.get(mode)))
            rows.append(dict(env.record(),mode=mode))
    print(split,item,seeds,flush=True)
    return rows


def first_alerts(start, end, packets, shift, delay):
    first = dict.fromkeys(SIGNALS)
    if not packets:
        return first
    hist = deque(maxlen=3)
    armed = False
    high = one = low = speed_count = 0
    for j,(a,b,g,s,f) in enumerate(packets):
        tick = start+5*j
        if tick % 10 != shift:
            continue
        arrival = tick+delay
        if arrival > end:
            break
        phase, mask = f >> 2, f & 3
        high = high+1 if phase < 2 and mask==3 else 0
        armed |= high>=2
        one = one+1 if armed and mask in (1,2) else 0
        low = low+1 if armed and mask==0 else 0
        speed_count = speed_count+1 if armed and s!=INVALID and s>=20 else 0
        ff = len(hist)==3 and sum(x[0] for x in hist)>=45 and 5*(a+b)<sum(x[0] for x in hist) and mask!=0
        gg = len(hist)>=2 and hist[-2][1]-g>=16
        flags = (phase==2, one>=2, ff, gg, speed_count>=2, (ff or gg) and speed_count>=2, low>=2)
        if armed:
            for name, flag in zip(SIGNALS,flags):
                if flag and first[name] is None:
                    first[name] = arrival
        hist.append((a+b,g))
    return first


def label(row):
    ev = shadow.event_ticks(row)
    loss, desk = ev["loss"], ev["desk"]
    if loss is not None and desk is not None and loss>=desk:
        loss = None
    return loss, desk, ev["damage"]


def bucket(t, loss, desk):
    if t is None:
        return "silent"
    if loss is None:
        return "non_target_alert"
    lead = 2*(loss-t)
    if lead > 150:
        return "too_early"
    if lead >= 40:
        return "timely"
    if lead > 0:
        return "short_lead"
    if desk is not None and t<desk:
        return "after_loss_before_desk"
    return "other_late"


def per_case(row):
    if row["item"]!="mug":
        return None
    packed=b64decode(row["samples"],validate=True)
    packets=tuple(PACK.iter_unpack(packed))
    start,end=row["tick0"],row["last_tick"]
    if packets and (start % 5 or not start+5*(len(packets)-1)<=end<start+5*len(packets)):
        raise ValueError("Invalid sensor clock")
    if not packets and start is not None:
        raise ValueError("Invalid empty capture")
    alerts={d:[first_alerts(start,end,packets,p,d) for p in SHIFTS] for d in DELAYS}
    return label(row),alerts


def analyze(rows, split):
    items,seeds,modes=seeds_items(split)
    want={(i,s,m) for i in items for s in seeds for m in modes}
    by={(r["item"],r["seed"],r["mode"]):r for r in rows}
    if len(rows)!=len(by) or set(by)!=want:
        raise ValueError("Incomplete/duplicate split")
    scores, stats, unique = {}, {}, {}
    for (i,s,m), row in sorted(by.items()):
        q=by[i,s,"rule"]
        if any(row[k]!=q[k] for k in ("start","yaw","pose_error_m_deg")):
            raise ValueError("Unpaired fixture")
        if split!="stress" and row["pulse_steps"]!=0:
            raise ValueError("Pressure outside stress")
        sc=scores.setdefault(i,{}).setdefault(m,Counter())
        ok=bool(row["strict"] if i=="mug" else row["success"])
        sc.update(n=1, success=ok, collision=row["collision"], damage="damage" in row["events"],
                  ik=row["reason"]=="IK", reached_pulse=row["pulse_steps"]>0,
                  full_pulse=row["pulse_steps"]==90)
        a=per_case(row)
        if a is None:
            continue
        (loss,desk,damage),alerts=a
        sc.update(target=loss is not None, strict_no_target=ok and loss is None,
                  no_acquisition="acquired" not in row["events"],
                  damage_before_any_loss=damage is not None and (loss is None or damage<loss),
                  damage_after_support=damage is not None and desk is not None and damage>=desk)
        if loss is not None:
            unique.setdefault("target",set()).add(s)
        for d, phases in alerts.items():
            for name in SIGNALS:
                t=[p[name] for p in phases]
                b=[bucket(x,loss,desk) for x in t]
                c=stats.setdefault(m,{}).setdefault(str(2*d),{}).setdefault(name,Counter())
                c.update(timely_any="timely" in b,timely_both=b==["timely","timely"],
                         strict_false_any=ok and loss is None and any(x is not None for x in t),
                         first_too_early_any="too_early" in b, first_short_any="short_lead" in b,
                         post_pre_desk_any="after_loss_before_desk" in b,
                         targets_silent_both=loss is not None and all(x is None for x in t),
                         damage_before_or_unwarned=damage is not None and all(x is None or x>=damage for x in t))
                for j, k in enumerate(b):
                    c["phase"+str(2*SHIFTS[j])+"_"+k]+=1
                if "timely" in b:
                    unique.setdefault((d,name),set()).add(s)
    return dict(scores=scores, stats=stats, distinct_target_fixtures=len(unique.get("target",())),
                distinct_timely_fixtures={str(2*d):{name:len(unique.get((d,name),())) for name in SIGNALS} for d in DELAYS})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=SPLITS)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--read",type=Path, nargs="+")
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.read:
        rows=[x for f in a.read for x in w.read(f)]
    else:
        items,seeds,_=seeds_items(a.split)
        model=r.inputs()
        jobs=[(a.split,i,list(seeds[j:j+2]),*model) for i in items for j in range(0,len(seeds),2)]
        rows=r.ct.flatten(job,jobs,a.workers)
        r.ct.write_json(a.out/"rows.json",rows)
    r.ct.write_json(a.out/"summary.json",analyze(rows,a.split))


if __name__=="__main__":
    main()
