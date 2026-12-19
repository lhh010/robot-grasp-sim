"""Development-only forced 46 mm trials; never selects a deployable action."""
import argparse
from pathlib import Path
import json
from unittest.mock import patch
from robot_grasp.so101 import mug_approach_gap as exp


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    cases={c.name:c for c in exp.CASES}
    rows=[]
    for f in sorted(a.source.glob("development_[0-9][0-9].json")):
        for r in json.loads(f.read_text()):
            if r["status"]!="evaluated":
                continue
            c=cases[r["case"]]
            scores=[(min(v["box_open_mm"],v["box_close_mm"]), float(k.split(",")[1]),v)
                    for k,v in r["narrow_scores"].items() if k.startswith("0.046,")]
            if c.name=="clear":
                margin,yaw,geom=None,0.,None
            elif scores:
                # Intentionally ignore the deployed threshold in this labeled dev-only lane.
                margin,yaw,geom=max(scores,key=lambda x:(min(x[0],x[2]["cup_open_mm"]),-abs(x[1])))
            else:
                continue
            est=exp.base.PickEstimate(**r["estimate"])
            with patch.object(exp.vision.prior.bench,"Trial",exp.ApproachTrial):
                env=exp.vision.make_scene(c.scene)
            rec=exp.trial(env,c,r["seed"],est,r["action"],"forced_dev",.046,yaw,None)
            rows.append(dict(case=c.name,seed=r["seed"],nominal_box_margin_mm=margin,
                             nominal_geometry=geom,forced=rec,stock=r["stock"]))
    exp.base.write_json(a.out,rows)

if __name__=="__main__":
    main()
