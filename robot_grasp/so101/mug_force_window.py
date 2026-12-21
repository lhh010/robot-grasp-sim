"""Force floor study with read-only placement and retention metrics."""
import argparse
from collections import Counter, deque
import gzip
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import mug_action_replay as r, mug_upright_gate as gate

DEV = tuple(range(5611000,5611012))
TEST = tuple(range(5610100,5610112))
FLOORS = (.40,.42,.44,.46,.48)


class ObserveMug:
    def reset(self, seed, noisy=False):
        super().reset(seed,noisy)
        self.settle = deque(maxlen=gate.WINDOW)
        self.streak = {}
        self.air = None

    def measure(self):
        super().measure()
        if self.item != "mug":
            return
        if self.phase == "retreat":
            self.settle.append(gate.sample(self))
        if self.phase not in ("lift","carry","place","release","retreat"):
            return
        z = float(self.d.xpos[self.body,2])
        now = float(self.d.time)
        if self.air is None and z > .075:
            self.air = now
            self.events["airborne"] = self.state()
        if self.air is not None and now > self.air and "desk_after_air" not in self.events:
            desk = self.m.geom("desk").id
            wrench = np.zeros(6)
            load = 0.
            for j,c in enumerate(self.d.contact):
                a,b = map(int,c.geom)
                if (a==desk and b in self.parts) or (b==desk and a in self.parts):
                    mj.mj_contactForce(self.m,self.d,j,wrench)
                    load += float(wrench[0])
            if load > .05:
                self.events["desk_after_air"] = dict(self.state(),desk_N=load)
        both = sum(v > .01 for v in self.force)
        if self.phase in ("lift","carry") and z > .075 and both == 2 and "acquired" not in self.events:
            self.events["acquired"] = self.state()
        if "acquired" not in self.events or self.phase not in ("lift","carry","place"):
            return
        for n,key in ((1,"one_sided"),(0,"both_off")):
            if key in self.events:
                continue
            if both != n:
                self.streak.pop(key,None)
                continue
            if key not in self.streak:
                self.streak[key]=[0,self.state()]
            self.streak[key][0]+=1
            if self.streak[key][0] == 10:
                self.events[key]=dict(onset=self.streak[key][1],confirmed=self.state())

    def record(self):
        s=dict(self.score,events=self.events)
        if self.item=="mug":
            s["upright"]=gate.summarize(list(self.settle),self.released)
            s["strict"]=bool(s["success"] and s["upright"]["upright_bottom_supported"])
        else:
            s["strict"]=None
        return s


class WindowTrial(ObserveMug,r.TraceTrial):
    pass


class WindowContinuous(ObserveMug,r.TraceContinuous):
    pass


def command(action,floor):
    a=np.asarray(action,dtype=float).copy()
    if floor is not None:
        a[2]=max(a[2],(floor-.46)/.12)
    return a


def evaluate(job):
    split,item,seeds,source,local,yaw,selected=job
    env=WindowContinuous(r.ct.TARGET,item)
    rule=WindowTrial(r.ct.TARGET,item)
    rows=[]
    for seed in seeds:
        rule.reset(seed,True)
        list(rule.run(r.RULE))
        rows.append(dict(rule.record(),split=split,mode="rule"))
        env.reset(seed,True)
        ob=env.observe()
        ctx=r.ct.context(r.ct.TARGET,item,ob["pick_xy_m"],ob["yaw_deg"])
        raw=r.ct.infer(ctx,{"source":source,"actor":local},"actor")
        a,_=r.yr.adjust(ctx,item,raw,yaw,source,local)
        levels={f"floor_{f:.2f}":f for f in FLOORS} if split=="dev" else {"selected":selected,"reference_046":.46}
        done={}
        for mode,f in {"actor":None,**levels}.items():
            u=command(a,f if item=="mug" else None)
            k=tuple(u)
            if k not in done:
                env.reset(seed,True)
                env.evaluate(u)
                done[k]=env.record()
            rows.append(dict(done[k],split=split,mode=mode,changed=bool(u[2]!=a[2])))
    return rows


def select(rows):
    by={(x["seed"],x["mode"]):x for x in rows}
    if len(rows)!=len(DEV)*(2+len(FLOORS)) or len(by)!=len(rows) or any(x["split"]!="dev" or x["item"]!="mug" for x in rows):
        raise ValueError("Selector accepts only the complete development split")
    decision=[]
    for f in FLOORS:
        pairs=[(by[s,"actor"],by[s,f"floor_{f:.2f}"]) for s in DEV]
        gain=sum(not a["strict"] and b["strict"] for a,b in pairs)
        loss=sum(a["strict"] and not b["strict"] for a,b in pairs)
        harm=sum(any(k not in a["events"] and k in b["events"] for k in ("damage","collision")) for a,b in pairs)
        decision.append(dict(floor=f,gain=gain,loss=loss,new_harm=harm,eligible=bool(gain and not loss and not harm)))
    best=sorted((row for row in decision if row["eligible"]),key=lambda row:(-row["gain"],row["floor"]))
    return dict(selected=best[0]["floor"] if best else None,development=decision)


def summarize(rows,pick,split):
    expected={(i,s,m) for i in (("mug",) if split=="dev" else r.ct.ITEMS)
              for s in (DEV if split=="dev" else TEST)
              for m in ("rule","actor",*([f"floor_{f:.2f}" for f in FLOORS] if split=="dev" else ["selected","reference_046"]))}
    by={(x["item"],x["seed"],x["mode"]):x for x in rows}
    if len(by)!=len(rows) or by.keys()!=expected or any(x["split"]!=split for x in rows):
        raise ValueError("Missing or duplicate replay rows")
    out={}
    for i,s,m in sorted(expected):
        x,a=by[i,s,m],by[i,s,"actor"]
        if any(x[k]!=a[k] for k in ("start","yaw","pose_error_m_deg")):
            raise ValueError("Fixture mismatch")
        if m!="rule":
            f=pick if m=="selected" else .46 if m=="reference_046" else float(m[6:]) if m.startswith("floor_") else None
            if command(a["action"],f if i=="mug" else None).tolist()!=x["action"]:
                raise ValueError("Action intervention mismatch")
        q=out.setdefault(i,{}).setdefault(m,Counter())
        q.update(n=1,stock=x["success"],strict=bool(x["strict"]),damage="damage" in x["events"],
                 collision=x["collision"],ik=x["reason"]=="IK",changed=x.get("changed",False),
                 rescued=bool(x["strict"] and not a["strict"]),lost=bool(a["strict"] and not x["strict"]),
                 one_sided="one_sided" in x["events"],both_off="both_off" in x["events"],
                 acquired="acquired" in x["events"])
    return out


def read(path):
    op=gzip.open if path.suffix==".gz" else open
    with op(path,"rt",encoding="utf-8") as f:
        return json.load(f)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("step",choices=("dev","test","verify"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    d=args.out
    d.mkdir(parents=True,exist_ok=True)
    if args.step=="verify":
        dev,test=[read(d/(s+".json.gz")) for s in ("dev","test")]
        sel=select(dev)
        assert sel==read(d/"selection.json")
        assert {s:summarize(x,sel["selected"],s) for s,x in (("dev",dev),("test",test))}==read(d/"summary.json")
        print(len(dev),len(test),"verified")
        return
    split=args.step
    pick=None
    if split=="test":
        dev=read(d/"dev.json")
        sel=select(dev)
        assert sel==read(d/"selection.json")
        pick=sel["selected"]
    seeds=DEV if split=="dev" else TEST
    argspec=r.inputs()
    jobs=[(split,i,seeds[j:j+3],*argspec,pick)
          for i in (("mug",) if split=="dev" else r.ct.ITEMS) for j in range(0,len(seeds),3)]
    rows=r.ct.flatten(evaluate,jobs,args.workers)
    counts=summarize(rows,pick,split)
    r.ct.write_json(d/(split+".json"),rows)
    if split=="dev":
        r.ct.write_json(d/"selection.json",select(rows))
    else:
        r.ct.write_json(d/"summary.json",dict(dev=summarize(dev,pick,"dev"),test=counts))


if __name__=="__main__":
    main()
