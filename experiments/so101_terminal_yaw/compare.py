"""Seed-block descriptive comparison; do not treat layouts as independent."""
import argparse
import random
from pathlib import Path
from robot_grasp.so101 import terminal_yaw as p

def compare(rows):
    p.summarize(rows,"holdout")
    by={(r["seed"],r["case"]):r for r in rows}
    seeds=list(p.SEEDS["holdout"])
    names=[c.name for c in p.cases("holdout")]
    rng=random.Random(600)
    draws=[rng.choices(seeds,k=len(seeds)) for _ in range(4000)]
    out={}
    for label,layouts in [(n,[n]) for n in names]+[("all",names)]:
        def values(s):
            return [int(by[s,n]["lanes"]["extension"]["strict_body_clean"])-
                    int(by[s,n]["lanes"]["baseline"]["strict_body_clean"]) for n in layouts]
        delta={s:sum(values(s))/len(layouts) for s in seeds}
        dist=sorted(sum(delta[s] for s in draw)/len(seeds) for draw in draws)
        out[label]=dict(delta_pp=round(100*sum(delta.values())/len(seeds),2),
                        rescue=sum(v>0 for s in seeds for v in values(s)),
                        regression=sum(v<0 for s in seeds for v in values(s)),
                        descriptive_95_pp=[round(100*dist[i],2) for i in (100,3899)])
    return out

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("files",nargs="+",type=Path);a.add_argument("--out",required=True,type=Path);args=a.parse_args()
    p.base.write_json(args.out,compare([r for f in args.files for r in p.old.read(f)]))
