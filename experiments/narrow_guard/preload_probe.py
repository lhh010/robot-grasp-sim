"""Retrospective diagnostic only. Run with python -m experiments.narrow_guard.preload_probe."""
from robot_grasp.so101 import descent_guard as g


class Preload(g.Trial):
    def measure_grip(self, obs, paths, mode):
        self.preload = mode == "pre"
        self.threshold = len(dict(paths)["close"]) - 1 - 50
        return super().measure_grip(obs, paths, "guard")

    def closing_effort(self, grip, i):
        if self.preload and self.phase == "close" and i >= self.threshold:
            return -.85
        return super().closing_effort(grip, i)


def main():
    for args in [
        ("holdout", "box", 37, 39, 9060102, 145),
        ("holdout", "box", 37, 39, 9060104, 145),
        ("dev", "box", 36, 38, 9101000, 155),
    ]:
        row = g.a.simulate(args, Preload, ("base", "pre"))
        for mode in ("base", "pre"):
            run = g.a.run_of(row, mode)
            alarm = run["intervention"]["alarm"]["first"] or {}
            print(args[4], mode, run["success"], run["collision"], run["released"],
                  round(run["peak"], 3), alarm.get("phase"))


if __name__ == "__main__":
    main()
