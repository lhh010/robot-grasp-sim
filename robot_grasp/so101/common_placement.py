"""Common independent cohort for alpha.48–52 placement controls."""
from collections import Counter
import lzma

from robot_grasp.so101 import narrow_guard as n, uniform_descent as u

g,a=n.g,n.a
p,t=a.p,a.t
TRIALS={"stock":p.Trial,"early":p.Trial,"early_slow":g.Trial,
        "dwell":a.Trial,"tail":a.Trial,"uniform863":u.Trial,"uniform1007":u.Trial,"guard":g.Trial}
MODES=tuple(TRIALS)
CONTRASTS=(("guard","early_slow"),("guard","stock"),("early_slow","stock"),
           ("early_slow","early"),("early_slow","dwell"),("tail","early_slow"),
           ("uniform863","early_slow"),("uniform1007","early_slow"))
OBJECTS=(("box",37,39,145),("box",35,37,150),("box",39,41,155),("box",42,44,145),
         ("box",56,58,135),("cylinder",38,40,145),("cylinder",49,51,135),("cylinder",55,57,145))
SEEDS={"dev":range(9111000,9111002),"holdout":range(9110100,9110112)}


def jobs(split):
    objects=(OBJECTS[0],OBJECTS[1],OBJECTS[6]) if split=="dev" else OBJECTS
    return [(split,s,w,h,k,m) for k in SEEDS[split] for s,w,h,m in objects]


def simulate(args):
    _,shape,w,h,seed,mass=args
    item=t.f.vision.Fixture("stop_0",shape,(w,w,h))
    model,data=t.f.live.begin(item,t.e.KEY)
    body=model.geom_bodyid[model.geom("shape").id]
    model.body_inertia[body]*=mass/90
    model.body_mass[body]=mass/1000
    t.d.mj.mj_setConst(model,data)
    with t.d.mj.Renderer(model,height=t.f.vision.PIXELS,width=t.f.vision.PIXELS) as rr:
        obs,exp,_=t.f.live.observe(item,seed,0,"clean",model,data,rr)
    frames,_=t.f.a.frames_of(obs,exp,"clean",0)
    _,old=t.f.a.observe_plan(frames)
    plan,reason=t.f.fresh(old,frames[old["frame"]])
    accepted=reason=="complete" and plan["frame"]==0
    decision=dict(status="candidate" if accepted else "reject",reason=reason,frame=old["frame"],
                  candidate=plan["candidate"] if accepted else None)
    row=dict(args=args,decision=decision,frames=[t.f.a.encode(x) for x in frames],results={})
    if not accepted:
        return row
    obs.update(candidate=plan["candidate"],observation=t.f.vision.propose(plan["image"]),
               depth_sha256=t.f.a.sha(plan["image"]))
    def execute(cls,m):
        arm=cls("so101",item)
        arm.models=t.f.s.frozen()
        arm.args=tuple(args[1:])
        arm.scene_args=args
        arm.rule=t.d.g.RULE
        arm.loss_channel="mixed"
        return t.f.p.run_arm(arm,obs,physics={t.e.KEY:(mass/1000,1.)},grips=(m,))
    for mode,cls in TRIALS.items():
        row["results"][mode]=execute(cls,mode)
    if args[0]=="dev":
        ref=execute(p.Trial,"early_slow")
        if ref["status"]=="admitted":
            row["parity"]=ref["values"][t.e.KEY][0]["trajectory"]
    return row


def case(row,args):
    if row["results"] and set(row["results"])!=set(MODES):
        raise ValueError("missing lane")
    x=a.case(row,args)
    if "early_slow" not in x:
        return x
    if args[0]=="dev" and row.get("parity")!=a.run_of(row,"early_slow")["trajectory"]:
        raise ValueError("observer changed trajectory")
    pair=n.case(row,args)
    for k in ("early_slow","guard","trigger"):
        x[k]=pair[k]
    for mode in ("uniform863","uniform1007"):
        r=a.run_of(row,mode)
        a.check_prefix(a.run_of(row,"early"),r,u.STEPS[mode]-575)
        x[mode]=a.outcome(r)
    for m in MODES:
        r=a.run_of(row,m)
        x[m]["pre_place_abort"]=(r["intervention"]["abort"] or {}).get("step",10**6)<=r["intervention"]["planned"]["carry"]
        x[m]["safe"]=t.d.g.v.safe(r)
        x[m]["jaw"]=r["telemetry"]["events"].get("jaw_collision")
        x[m]["withdrawal"]=r["withdrawal"]["status"]
    return x


def analyze(rows,expected):
    pairs=[case(row,args) for row,args in zip(rows,expected,strict=True)]
    def stats(cases):
        report=a.report(cases,MODES,CONTRASTS,911)
        admitted=[x for x in cases if "guard" in x]
        report["triggers"]=sum(bool(x["trigger"]) for x in admitted)
        for m,z in report["totals"].items():
            z.update(jaw=sum(bool(x[m]["jaw"]) for x in admitted),
                     pre_place_abort=sum(x[m]["pre_place_abort"] for x in admitted),
                     safe=sum(x[m]["safe"] for x in admitted),
                     withdrawal=Counter(x[m]["withdrawal"] for x in admitted))
        return report
    groups={}
    for s,w,h,m in OBJECTS:
        selected=[x for x in pairs if tuple(x["args"][1:4])==(s,w,h) and x["args"][-1]==m]
        if selected:
            groups[f"{s}_{w}x{h}_{m}"]=stats(selected)
    return dict(cases=pairs,total=stats(pairs),groups=groups)


def collect(task):
    path,args=task
    rows=[simulate(x) for x in args]
    for x,arg in zip(rows,args):
        case(x,arg)
    tmp=path.with_suffix(".tmp")
    tmp.write_bytes(lzma.compress(t.d.c.canonical(rows),preset=3))
    tmp.replace(path)


def history():
    names=("placement_descent","descent_timing","descent_guard","uniform_descent","narrow_guard")
    from pathlib import Path
    import json
    result={}
    for name in names:
        rows=json.loads((Path("experiments")/name/"holdout/summary.json").read_bytes())["cases"]
        seeds={x["args"][4] for x in rows}
        if seeds & set(SEEDS["holdout"]):
            raise ValueError("reused seed")
        result[name]=dict(n=len(rows),seed_count=len(seeds),geometries=len({tuple(x["args"][1:4]) for x in rows}))
    return result


if __name__=="__main__":
    a.main(collect,jobs,analyze,history)
