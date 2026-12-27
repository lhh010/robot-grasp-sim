"""Run one headless SO-101 observation, planning, grasp and placement episode."""
import argparse
import gzip
import json
from pathlib import Path

import mujoco as mj

from robot_grasp.so101 import fresh_contact as f

POLICIES = f.live.POLICIES
CASES = f.live.CASES


def outcome(arm,run):
    if not run:
        return arm["status"]
    result = run["result"]
    if result["success"]:
        return "success"
    if result["collision"]:
        return "collision"
    if not result["lift"]:
        return "lift_failed"
    if not result["release"]["released"]:
        return "release_failed"
    return "placement_failed"


def summary(row):
    result = row["result"]
    obs = result["input"]
    arm = result["arms"]["so101"]
    runs = arm["values"].get(result["physics"],[None]*2)
    actions = {}
    for policy,run in zip(POLICIES,runs):
        status = outcome(arm,run)
        data = dict(status=status,executed=run is not None,flags=f.p.flags(run))
        if run:
            r = run["result"]
            data.update(switch_ms=2*run["switch"] if run["switch"] else None,
                        normal_Ns=run["normal_Ns"],peak_N=r["peak_finger_N"],
                        release=r["release"]["released"],placement=r["placement"],
                        decisions=run["decision"],trajectory=r["trajectory_sha256"])
        actions[policy] = data
    return dict(robot="so101",model_sha256=f.s.DIGEST,shape=obs["shape"],
                dimensions_mm=obs["dimensions_mm"],physics=result["physics"],
                case=row["case"],blocked=row["blocked"],seed=obs["seed"],wait_ms=row["wait_ms"],reason=row["reason"],
                extra_frame=row["extra"] is not None,frame=1+row["wait_ms"]//34,
                candidate=obs["candidate"],preflight=arm["status"],
                evaluation=row["final"],actions=actions)


def run(shape,width,height,physics,seed,case,blocked=False):
    if shape not in f.s.SHAPES or physics not in f.s.PHYSICS or case not in CASES:
        raise ValueError("unsupported fixture, physics or mask")
    if not 0<=seed<2**32 or not 20<=width<=80 or not 18<=height<=80:
        raise ValueError("expected uint32 seed, 20–80 mm width and 18–80 mm height")
    item = f.vision.Fixture("single_0",shape,(width,width,height))
    model,data = f.live.begin(item,physics)
    trial = f.live.Trial("so101",item)
    trial.models = f.s.frozen()
    with mj.Renderer(model,height=f.vision.PIXELS,width=f.vision.PIXELS) as renderer:
        row = f.static_case(item,seed,0,physics,case,model,data,renderer,trial,blocked=blocked)
    row.update(blocked=blocked,model_sha256=f.s.DIGEST)
    verify(row)
    return row


def verify(row):
    result = row["result"]
    obs = result["input"]
    if obs["identity"]!="single_0" or obs["shape"] not in f.s.SHAPES:
        raise ValueError("expected standalone rigid fixture")
    if row["model_sha256"]!=f.s.DIGEST or type(row["blocked"])!=bool:
        raise ValueError("unexpected model or recovery mode")
    if len(row["frames"]) not in (1,2,3) or any(
            x["step"]!=800+j*17 for j,x in enumerate(row["frames"])):
        raise ValueError("wrong camera timing")
    f.verify_vision(row,None,blocked=row["blocked"])
    f.p.validate_pairs([result],{("single_0",obs["seed"]):tuple(obs["dimensions_mm"])},
        arms=("so101",),physics={result["physics"]:f.s.PHYSICS[result["physics"]]},
        grips=(.60,.60),shape=obs["shape"])
    f.live.verify_runs(result,f.s.frozen())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape",choices=f.s.SHAPES,default="box")
    parser.add_argument("--width-mm",type=int,default=43,help="side length or diameter")
    parser.add_argument("--height-mm",type=int,default=39)
    parser.add_argument("--physics",choices=tuple(f.s.PHYSICS),default="90g_mu1.0")
    parser.add_argument("--seed",type=int,default=6190001)
    parser.add_argument("--case",choices=CASES,default="strips")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--blocked",action="store_true",help="mask the fourth exposure if requested")
    parser.add_argument("--verify",type=Path,help="audit a saved episode instead of simulating")
    args = parser.parse_args()
    if args.verify:
        row = json.loads(gzip.decompress(args.verify.read_bytes()))
        verify(row)
    else:
        row = run(args.shape,args.width_mm,args.height_mm,args.physics,args.seed,args.case,args.blocked)
    report = summary(row)
    args.out.mkdir(exist_ok=True,parents=True)
    if not args.verify:
        blob = json.dumps(row,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
        (args.out/"episode.json.gz").write_bytes(gzip.compress(blob,mtime=0))
    f.live.m.write(args.out/"summary.json",report)
    print("Frame",report["frame"],"sensor wait",report["wait_ms"],"ms",report["reason"])
    for name,action in report["actions"].items():
        print(name,action["status"],"boost (ms)",action.get("switch_ms"))


if __name__=="__main__":
    main()
