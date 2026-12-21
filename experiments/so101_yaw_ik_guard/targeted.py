"""Plan-only selection followed by physics on every retained. Separate diagnostic."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from robot_grasp.so101 import yaw_ik_guard as exp

SCAN = tuple(range(5580200,5580224))


def scan(job):
    item, weights, fit = job
    trial = exp.ct.ContinuousTrial(exp.ct.TARGET,item)
    mode = "yaw_nopose_2"
    rows = []
    for seed in SCAN:
        trial.reset(seed,True)
        obs = trial.observe()
        ctx = exp.ct.context(exp.ct.TARGET,item,obs["pick_xy_m"],obs["yaw_deg"])
        base = exp.ct.infer(ctx,weights,mode)
        adjusted,_ = exp.yaw.adjust(ctx,item,base,fit,weights["source"],weights[mode])
        before, after = exp.probe(trial,seed,base), exp.probe(trial,seed,adjusted)
        rows.append(dict(item=item,seed=seed,base_plan=before,adj_plan=after,
                         selected=before["reachable"] and not after["reachable"]))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    args=p.parse_args()
    assert not(set(SCAN)&set(exp.SEEDS))
    weights,fits = exp.inputs()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        inspected = [r for seq in pool.map(scan,[(i,weights,fits[2]) for i in exp.ct.ITEMS]) for r in seq]
        kept = [(r["item"],(r["seed"],),(2,),weights,fits,"targeted") for r in inspected if r["selected"]]
        outputs = [r for seq in pool.map(exp.evaluate,kept) for r in seq]
    assert len(inspected)==120 and len(outputs)==3*len(kept)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    exp.ct.write_json(args.out,dict(inspected=inspected,retained_rollouts=outputs))


if __name__=="__main__":
    main()
