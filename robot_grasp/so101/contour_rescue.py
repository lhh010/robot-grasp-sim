"""Supplementary execution of the 14 previously width-rejected square box scenes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path

from robot_grasp.so101 import square_yaw as q

ROOT = Path("experiments/contour_rescue")


def run(record):
    dims = tuple(record["dimensions_mm"])
    item = q.vision.Fixture(f"rescue_{dims[0]}","box",dims)
    model = q.vision.scene(item)
    q.p.pick.physics(model,model.geom("desk").id,model.geom("shape").id)
    data = q.mj.MjData(model)
    with q.mj.Renderer(model,height=q.vision.PIXELS,width=q.vision.PIXELS) as renderer:
        obs = q.p.pick.observed_fixture(item,record["seed"],model,data,renderer)
    if obs["candidate"] or obs["depth_sha256"]!=record["depth"]:
        raise ValueError("width rejection or depth differs from preflight")
    obs["candidate"] = record["contour"]["candidate"]
    arm = q.p.run_arm(q.b.Trial("so101",item),obs,physics=q.PHYSICS,grips=("boost100",))
    return dict(input=obs,arms={"so101":arm})


def selected():
    records = json.loads((ROOT/"proposals.json").read_bytes())
    return [r for r in records if not r["axis"]["accepted"] and r["contour"]["accepted"]]


def summarize(rows):
    expected = {(f"rescue_{r['dimensions_mm'][0]}",r["seed"]):tuple(r["dimensions_mm"]) for r in selected()}
    q.p.validate_pairs(rows,expected,arms=("so101",),physics=q.PHYSICS,grips=(.60,))
    result = {}
    for key in q.PHYSICS:
        flags = [q.p.flags(row["arms"]["so101"]["values"].get(key,[None])[0]) for row in rows]
        result[key] = {f:sum(x[f] for x in flags) for f in flags[0]}
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(run,selected()))
    report = summarize(rows)
    (args.out/"cases.json.gz").write_bytes(gzip.compress(json.dumps(rows,allow_nan=False).encode(),mtime=0))
    q.s.m.write(args.out/"summary.json",report)
