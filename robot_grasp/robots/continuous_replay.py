"""Run one headless continuous or baseline grasp; optionally save a 50 Hz trace."""
import argparse
import json
from pathlib import Path

import numpy as np

from robot_grasp.robots.continuous_control import ContinuousTrial
from robot_grasp.robots.continuous_transfer import OUT,TARGET,context,infer,write_json
from robot_grasp.robots.robot_bench import ARMS,ITEMS,Trial
from robot_grasp.robots.transfer_ppo import GRIPS,MODES,choose,load_models


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--robot",choices=ARMS,default=TARGET)
    p.add_argument("--item",choices=ITEMS,default="bottle")
    p.add_argument("--seed",type=int,default=4350101)
    p.add_argument("--mode",choices=MODES+("zero","adapt_5","adapt_15","scratch_15",
                                           "source_heldout","adapt_15_no_slip","adapt_15_open_loop"),
                   default="adapt_15")
    p.add_argument("--known-pose",action="store_true")
    p.add_argument("--trace",type=Path)
    a = p.parse_args()
    if a.mode in MODES:
        if a.trace:
            p.error("50 Hz tactile traces are available for continuous policies only")
        env = Trial(a.robot,a.item)
        env.reset(a.seed,not a.known_pose)
        list(env.run(GRIPS[choose(env,a.mode,load_models())]))
        row = env.score
    else:
        if (a.robot==TARGET)==(a.mode=="source_heldout"):
            p.error("SO-101 uses zero/adapt/scratch; the four source arms use source_heldout")
        env = ContinuousTrial(a.robot,a.item)
        env.reset(a.seed,not a.known_pose)
        obs=env.observe()
        with np.load(OUT/"actors.npz",allow_pickle=False) as f:
            mode = "adapt_15" if a.mode.startswith("adapt_15_") else a.mode
            command = infer(context(a.robot,a.item,obs["pick_xy_m"],obs["yaw_deg"]),dict(f),mode)
        if a.mode=="adapt_15_no_slip":
            command[3] = -1.
        row = env.evaluate(command,feedback=a.mode!="adapt_15_open_loop")
        if a.trace:
            a.trace.parent.mkdir(parents=True,exist_ok=True)
            write_json(a.trace,{"score":row,"trace":env.trace})
    print(json.dumps(row,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
