"""Matched MuJoCo trials for five exploration schedules."""
from concurrent.futures import ProcessPoolExecutor
import json
import mujoco as mj
from clutter import HEIGHT,WIDTH,ROOT,observe,candidates
from clutter_env import Table
from exploration import PLANS
from vision_env import capture
import risk_policy

DATA = ROOT/"exploration_samples.json"
SEEDS = range(86000,86024)


def collect(seed):
    e = Table()
    e.setup(seed,"adaptive")
    with mj.Renderer(e.m,HEIGHT,WIDTH) as r:
        poses = observe(*capture(r,e,seed),e.weights)
    # Hold the target fixed; compare sensing schedules, not different planners.
    scan = {}
    choice,_ = risk_policy.select(poses,{},[],scan)
    if choice is None or "mm" in choice:
        picks = candidates(poses,{})
        if not picks:
            return None
        choice = picks[0]
        p = poses[choice["index"]]
        pred = risk_policy.predict(risk_policy.load(),[risk_policy.features(p,choice,0,None)])
        scan["forecast"] = risk_policy.describe(pred[0])
    results = []
    for plan in PLANS:
        e.setup(seed,"adaptive")
        e.schedule = plan
        e.scans.append(dict(forecast=scan["forecast"]))
        list(e.run_pick(poses,choice,0))
        log = e.log[0]
        info = e.scans[0]["exploration"]
        results.append(dict(plan=plan,reason=log["reason"],duration=log["duration"],
                            peak=log["peak_N"],seconds=info["seconds"],
                            first=info["cycles"][0] if len(plan)==1 else None))
    return dict(seed=seed,context=info["context"],results=results)


if __name__=="__main__":
    rows = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for row in pool.map(collect,SEEDS):
            if row:
                rows.append(row)
                print(row["seed"],[s["reason"] for s in row["results"]],flush=True)
                DATA.write_text(json.dumps(rows,indent=2)+"\n",encoding="utf-8")
