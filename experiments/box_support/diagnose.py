"""Reproduce an archived alarm without the plate observer. Never replace the case."""
from robot_grasp.so101 import descent_timing, rigid_drive, region_trials
from experiments.box_support.run import ROOT


def compare():
    case = region_trials.read_xz(ROOT / "dev/012.xz")[3]
    trial = descent_timing.simulate(tuple(case["args"][:6]), rigid_drive.Trial, ("drive95",))
    run = descent_timing.run_of(trial, "drive95")
    for field, actual in (("trajectory", run["trajectory"]), ("outcome", descent_timing.outcome(run)),
                          ("depth", trial["frames"][0]), ("plan", run["intervention"]["planned"])):
        if actual != case[field]:
            raise ValueError(f"control drift: {field}")
    return dict(args=case["args"], trajectory=run["trajectory"], outcome=case["outcome"],
                abort=run["intervention"]["abort"], first=run["intervention"]["alarm"]["first"])


if __name__ == "__main__":
    print(compare())
