"""Post-collection audit; does not train or change the frozen decision rule."""
import argparse
import json
import math

from robot_grasp.so101 import ordered_tactile as o, tactile_timing as t


def main(repeat=False):
    root=o.ROOT
    rows={part:o.load(part,root/part) for part in o.SEEDS}
    pairs=comparisons=missing=0
    for rs in rows.values():
        for r in rs:
            assert r["gate"]=="admitted" and r["guard"] is True
            assert [v[0] for v in r["trace"]]==list(range(1,r["close"]+max(o.TIMES)//2+2,10))
            for stream in o.STREAMS:
                ch=o.channel(r["args"],stream)
                # The old extractor expects an unused pad-shear field in this position.
                old=[[x[0],x[1],x[2],x[3],0,x[4]] for x in r["trace"]]
                actual=o.observations(r,stream)
                for ms in o.TIMES:
                    ref=t.extract(old,r["close"]+ms//2,ch)
                    got=actual[str(ms)]
                    assert (ref is None)==(got is None),(r["args"],ms)
                    if ref is not None:
                        assert got[:6]==ref,(r["args"],ms)
                        comparisons+=1
                    else:
                        missing+=1
            assert all(math.isclose(v,.95,abs_tol=1e-9) for pair in r["drive100"] for v in pair)
            assert r["mixed"]["box_finger"]==r["args"][-1]
            assert r["mixed"]["box_desk"]==1.6
        pairs+=len(rs)//2
    print("matched surface pairs",pairs,"exact baseline vectors",comparisons,"matching missing",missing)
    print("exact fixed 0.95 N drive, surface contact, absolute trace checks",sum(map(len,rows.values())))
    model=json.loads((root/"model.json").read_bytes())
    assert o.train(rows["train"])==model["model"]
    assert o.calibrate(o.predictions(model["model"],o.cohort(rows["dev"],9150)))==model["threshold"]
    s=json.loads((root/"holdout/summary.json").read_bytes())
    for data in s["data"].values():
        for ms in map(str,o.TIMES):
            for kind in o.KINDS:
                accepted=[r for r in data["cases"] if r["votes"][ms][kind] is not None
                          and r["votes"][ms][kind]<=model["threshold"][ms][kind]]
                m=data["total"][ms][kind]["conservative"]
                assert m["heavy_as_light"]==sum(r["args"][5]==155 for r in accepted)
                assert m["coverage"]==len(accepted)
                assert all(r["features"][ms] is not None for r in accepted)
    print("retrained model/calibration exact; all reported conservative accepted/heavy counts exact")
    if repeat:
        for r in (rows["train"][0],rows["dev"][1]):
            fresh=o.simulate(tuple(r["args"]))
            assert json.loads(json.dumps(fresh,sort_keys=True))==r,r["args"]
        print("two fresh simulations reproduced the complete stored row")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeat",action="store_true")
    main(p.parse_args().repeat)
