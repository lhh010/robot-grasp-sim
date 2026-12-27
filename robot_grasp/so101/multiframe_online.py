"""Physical check of each reachable learned action against its recorded branch."""
import argparse
import json
from pathlib import Path

import numpy as np

from robot_grasp.so101 import multiframe as m

d,p = m.d,m.p


class OnlineTrial(d.Trial):
    def measure_grip(self,obs,paths,mode):
        rng = d.channel_rng(obs)
        nrng = np.random.default_rng([6102,obs["seed"],int(obs["identity"].split("_")[-1])])
        for _ in range(self.index+1):
            self.channel_draw = d.realization(rng)
            self.normal_noise = nrng.normal(0,.03,2)+nrng.normal(0,.05,(7,2))
        self.policy = mode
        self.history = []
        result = super().measure_grip(obs,paths,"low")
        result.update(mode=mode,decision=self.history)
        return result

    def contact_sample(self,phase):
        sample = super().contact_sample(phase)
        if phase!="lift" or self.switch is not None or self.count["lift"] not in (50,90):
            return sample
        step = self.count["lift"]
        packets = d.received([s["shear_N"] for s in self.samples],self.channel_draw,step)
        model = self.models[self.policy]
        score = None
        if step==50:
            boost = model["gate"] is None or d.wants_high(packets)
        else:
            normals = np.asarray([s["normal_N"] for s in self.samples[:7]])
            x = m.inputs(packets,np.maximum(0.,normals+self.normal_noise))
            score = float(m.risk(dict(x=x[None,:]),self.policy,model)[0])
            boost = sum(v is not None for v in packets)<3 or score>=model["gate"]
        self.history.append(dict(step=step,packets=packets,risk=score,boost=bool(boost)))
        if boost:
            self.switch = step
            self.nominal = .85
        return sample


def audit(rows,models):
    # Select by predicted action alone. Outcomes never enter the controller.
    selected = {}
    for row in rows:
        if row["arms"]["so101"]["status"]!="admitted":
            continue
        for r in m.cases([row]):
            choices = m.policies(r,models)
            for name in m.MODELS:
                for action in np.unique(choices[name]):
                    idx = int(np.flatnonzero(choices[name]==action)[0])
                    selected.setdefault((name,int(action)),(idx,row,r["physics"]))
            if len(selected)==len(m.MODELS)*3:
                break
        if len(selected)==len(m.MODELS)*3:
            break
    results = []
    for (mode,action),(index,row,key) in selected.items():
        obs = row["input"]
        item = p.pick.vision.Fixture(obs["identity"],"box",tuple(obs["dimensions_mm"]))
        trial = OnlineTrial("so101",item)
        trial.models,trial.index = models,index
        physical = p.run_arm(trial,obs,physics={key:m.PHYSICS[key]},grips=(mode,))
        saved = row["arms"]["so101"]
        actual = physical["values"][key][0]
        expected = saved["values"][key][action]
        exclude = ("mode","decision")
        clean = lambda r:{k:v for k,v in r.items() if k not in exclude}
        if physical["path_hash"]!=saved["path_hash"] or json.loads(json.dumps(clean(actual)))!=clean(expected):
            raise ValueError(f"trajectory mismatch {mode} {action}")
        results.append(dict(identity=obs["identity"],seed=obs["seed"],physics=key,draw=index,
                            policy=mode,action=m.MODES[action],trace=actual["decision"],
                            trajectory=actual["result"]["trajectory_sha256"]))
    if not results:
        raise ValueError("no admitted actions")
    return results


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    args = parser.parse_args()
    rows = p.cal.load(m.ROOT/"holdout")
    m.validate(rows,"holdout")
    models = json.loads((m.ROOT/"calibration/model.json").read_bytes())
    m.write(args.out,audit(rows,models))
