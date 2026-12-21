"""Separate diagnostic for the two previously published v0.49 failures."""
import argparse
from pathlib import Path

from robot_grasp.so101 import mug_late_unload as m


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    rows=m.evaluate(("v049_diagnostic","mug",(5610105,5610110),*m.w.r.inputs()))
    for s in (5610105,5610110):
        mode={r["mode"]:r for r in rows if r["seed"]==s}
        for a,b in (("hold44","late44"),("hold46","late46")):
            p,q=mode[a].get("activation"),mode[b].get("activation")
            if bool(p)!=bool(q) or (p and p["prefix"]!=q["prefix"]):
                raise ValueError("Unmatched diagnostic prefix")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    m.w.r.ct.write_json(args.out,rows)


if __name__=="__main__":
    main()
