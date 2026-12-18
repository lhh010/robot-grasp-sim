"""Compare ranking fits at three data budgets on fixed, measured candidate sets."""
import argparse
import json
from pathlib import Path

import numpy as np

from robot_grasp.household.household_learning import CLASSES, fit, select_pose


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    scenes=json.loads(a.data.read_text(encoding="utf-8"))["train"]
    groups=[[r for r in scenes if r["cls"]==i and r.get("trials")] for i in range(len(CLASSES))]
    if min(map(len,groups))<6:
        p.error("needs at least six training scenes per class")
    n=min(map(len,groups))-2
    audit=[r for g in groups for r in g[n:]]
    budgets=sorted(set((2,(2+n)//2,n)))
    result=[]
    for budget in budgets:
        train=[r for g in groups for r in g[:budget]]
        model=fit(train)
        rows=[]
        for r in audit:
            # The comparison is restricted to candidates that were physically
            # executed during collection; unexecuted choices are not guessed.
            options=[r["opts"][i] for i,_ in r["trials"]]
            outcomes=[o for _,o in r["trials"]]
            learn=outcomes[select_pose(options,model)]
            geom=outcomes[select_pose(options,model,False)]
            rows.append(dict(seed=r["seed"],name=r["name"],learn=learn["success"],
                             geom=geom["success"],oracle=any(o["success"] for o in outcomes)))
        result.append(dict(train_scenes=len(train),train_rollouts=sum(len(r["trials"]) for r in train),
                           audit_scenes=len(rows),
                           learned_success=sum(r["learn"] for r in rows),
                           geometry_success=sum(r["geom"] for r in rows),
                           candidate_oracle=sum(r["oracle"] for r in rows),rows=rows))
    a.out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print([{k:v for k,v in r.items() if k!="rows"} for r in result])


if __name__=="__main__":
    main()
