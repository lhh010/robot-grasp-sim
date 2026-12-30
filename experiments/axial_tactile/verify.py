"""Replay archived models and paired support without fitting to holdout."""
import argparse
from pathlib import Path
import json
import lzma
import numpy as np
from robot_grasp.so101 import axial_tactile as x


def compact(split,root):
    rows=x.load(split,root)
    dest=root/split
    temp=dest/"packed"
    temp.mkdir(exist_ok=False)
    for i,seed in enumerate(x.SEEDS[split]):
        group=[r for r in rows if r["args"][4]==seed]
        (temp/f"{i:03}.xz").write_bytes(lzma.compress(x.d.c.t.d.c.canonical(group),preset=3))
    new=[r for p in sorted(temp.glob("*.xz")) for r in json.loads(lzma.decompress(p.read_bytes()))]
    if new!=rows:raise ValueError("packing changed values")
    for p in dest.glob("*.xz"):p.unlink()
    for p in temp.glob("*.xz"):p.replace(dest/p.name)
    temp.rmdir()
    if x.load(split,root)!=rows:raise ValueError("packed cohort changed")


def matched(rows):
    result={}
    for ms in x.TIMES:
        channels={}
        for stream in x.STREAMS:
            p={tuple(row["args"][1:5])+(row["args"][6],row["args"][5]):x.packets(row,ms,stream) for row in rows}
            keys=sorted({key[:-1] for key in p})
            paired=[(p[key+(135,)],p[key+(155,)]) for key in keys]
            available=[(lo,hi) for lo,hi in paired if lo is not None and hi is not None]
            report={}
            for name,j in (("signed_tangent_N",6),("total_vertical_N",8),("apparent_kg",14)):
                delta=np.array([hi[j]-lo[j] for lo,hi in available])
                report[name]=dict(n=len(delta),positive=int(sum(delta>0)),
                                  median=float(np.median(delta)) if len(delta) else None,
                                  quantiles=np.quantile(delta,[.1,.9]).tolist() if len(delta) else None)
            channels[stream]=dict(pairs=len(keys),available=len(available),delta_heavy_minus_light=report)
        result[str(ms)]=channels
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=x.ROOT)
    p.add_argument("--compact",choices=tuple(x.SEEDS))
    p.add_argument("--write-match",action="store_true")
    opt=p.parse_args()
    root=opt.root
    if opt.compact:
        compact(opt.compact,root)
        return
    tr,dev=(x.load(s,root) for s in ("train","dev"))
    stored=json.loads((root/"model.json").read_bytes())
    model=x.fit(tr)
    calibration=x.calibrate(dev,model)
    summary=x.summarize(dev,model,calibration)
    expected=dict(model=model,calibration=calibration,gate=x.gate(summary))
    assert stored==expected
    assert json.loads((root/"dev"/"summary.json").read_bytes())==summary
    splits={"train":tr,"dev":dev}
    if (root/"holdout"/"summary.json").exists():
        hold=x.load("holdout",root)
        assert json.loads((root/"holdout"/"summary.json").read_bytes())==x.summarize(hold,model,calibration)
        splits["holdout"]=hold
    paired={s:matched(rows) for s,rows in splits.items()}
    if opt.write_match:x.dump(root/"matched_support.json",paired)
    else:assert json.loads((root/"matched_support.json").read_bytes())==paired
    print("Exact replay:",{s:len(rows) for s,rows in splits.items()}, "gate",stored["gate"])


if __name__=="__main__":main()
