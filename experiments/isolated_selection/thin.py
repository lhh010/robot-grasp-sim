"""Same-height static support counterexamples for the alpha.99 top-view filter."""
import argparse
import json
from collections import Counter
from pathlib import Path

import mujoco as mj
import numpy as np

from experiments.isolated_selection import bench, run
from robot_grasp.so101 import order_ablation, target_order as base
from robot_grasp.so101.active_occlusion import decode, encode

ROOT = run.ROOT / "thin"
LOW_N = 320
LOW_POS = np.array([0., -.215, .045])
LOW_FOV = 58.
PADS = {"direct": 0., "gray2": .002, "gray6": .006, "green2": .002}
METHODS = ("top", "reject", "wide", "narrow")


def jobs():
    return [(seed, pad, blind) for seed in range(10091000, 10091008)
            for blind in (False, True) for pad in PADS]


def low_camera():
    z = LOW_POS - [0., 0., .020]
    z /= np.linalg.norm(z)
    x = np.array([1., 0., 0.])
    return LOW_POS, np.column_stack((x, np.cross(z, x), z))


def fixture(job):
    """As in alpha.98, all geometry is static. Labels never go to the selector."""
    seed, pad, blind = job
    rng = np.random.default_rng(seed)
    xml, items, obstacles = [], [], []
    green = ".08 .80 .12"
    gray = ".35 .35 .35"

    def box(center, half, color=gray):
        center, half = np.array(center), np.array(half)
        obstacles.append([(center-half).tolist(), (center+half).tolist()])
        xml.append(f'<geom type="box" pos="{" ".join(map(str, center))}" '
                   f'size="{" ".join(map(str, half))}" rgba="{color} 1"/>')

    for i, bay in enumerate(base.BAYS):
        for sign in (-1, 1):
            box([bay + sign*.0325, 0, -.005], [.032, .08, .005])
        x, y = rng.uniform(-.002, .002, 2)
        x += bay + rng.choice([-1, 1])*.032
        marked = i == seed % 2
        h = PADS[pad] if marked else 0.
        if h:
            box([x, y, h/2], [.017, .017, h/2], green if pad == "green2" else gray)
        box([x, y, (.042+h)/2], [.017, .017, (.042-h)/2], green)
        if marked:
            box([x, y, .0425], [.006, .006, .0005], ".90 .04 .04")
            if blind:
                box([x, y-.033, .008], [.028, .003, .008])
        items.append(dict(center=[x, y], top=.042, half=[.017, .017],
                          eligible=marked and not h))
    for name, (pos, rot), fov in (("top", base.camera("top"), base.vision.FOV),
                                   ("low", low_camera(), LOW_FOV)):
        quat = np.empty(4)
        mj.mju_mat2Quat(quat, rot.ravel())
        xml.append(f'<camera name="{name}" pos="{" ".join(map(str, pos))}" '
                   f'quat="{" ".join(map(str, quat))}" fovy="{fov}"/>')
    scene = ('<mujoco><worldbody><light pos="0 0 .6" ambient=".35 .35 .35"/>'
             + "".join(xml) + '</worldbody></mujoco>')
    return scene, dict(items=items, obstacles=obstacles)


def capture(job):
    xml, truth = fixture(job)
    model = mj.MjModel.from_xml_string(xml)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    frames = {}
    for view, n in (("top", base.N), ("low", LOW_N)):
        with mj.Renderer(model, height=n, width=n) as renderer:
            renderer.update_scene(data, camera=view)
            rgb = encode(renderer.render())
            renderer.enable_depth_rendering()
            d = renderer.render()
            frames[view] = [rgb, encode(np.where((d > 0) & (d < 6.55),
                                                 np.rint(d*10000), 0).astype("<u2"))]
    return dict(job=job, truth=truth, frames=frames)


def witnesses(frame, candidate):
    n = LOW_N
    rgb = decode(frame[0], "u1", (n, n, 3)).astype(float)
    depth = decode(frame[1], "<u2", (n, n))/10000
    r, g, b = rgb.transpose(2, 0, 1)
    v, u = np.nonzero((depth > 0) & (g > 65) & (g > 1.45*r) & (g > 1.45*b))
    z = depth[v, u]
    f = n/(2*np.tan(np.deg2rad(LOW_FOV)/2))
    p = (n-1)/2
    pos, axes = low_camera()
    xyz = np.column_stack(((u-p)*z/f, (p-v)*z/f, -z)) @ axes.T + pos
    inside = np.all(np.abs(xyz[:, :2] - candidate["center"]) <= candidate["half"], axis=1)
    mm = xyz[inside, 2]*1000
    return dict(wide=int(np.count_nonzero((mm >= 1) & (mm <= 9))),
                narrow=int(np.count_nonzero((mm >= .25) & (mm <= 1.5))))


def decide(read):
    """Shared top fit. Return counterfactual decisions with per-method frame costs."""
    obs = base.observe(read("top"), "top")
    fits = [base.fit(obs, bay) for bay in base.BAYS]
    top = order_ablation.decide(lambda _: fits, "top", "filter")
    i = top["index"]
    counts = {} if i is None else witnesses(read("low"), fits[i])
    choices = {"top": dict(index=i, frames=1), "reject": dict(index=None, frames=1)}
    for band in ("wide", "narrow"):
        accepted = counts.get(band, 0) >= 6
        choices[band] = dict(index=i if accepted else None, frames=1+int(i is not None))
    return fits, counts, choices


def analyze(rows):
    if [tuple(r["job"]) for r in rows] != jobs():
        raise ValueError("missing or reordered thin-pad cases")
    cases = []
    for row in rows:
        if row["truth"] != fixture(row["job"])[1]:
            raise ValueError("changed support labels")
        fits, counts, decisions = decide(row["frames"].__getitem__)
        for d in decisions.values():
            d["outcome"] = base.score(dict(index=d["index"], attempts=[fits]), row["truth"])
        seed, pad, blind = row["job"]
        if pad == "direct":
            reference, direct = row["frames"], fits
        same = {v: reference[v] == frame for v, frame in row["frames"].items()}
        cases.append(dict(job=row["job"], fits=fits, counts=counts, decisions=decisions,
                          identical_frames=same, identical_fit=direct == fits))

    def summarize(group):
        result = {}
        for method in METHODS:
            records = [c["decisions"][method] for c in group]
            outcomes = Counter(r["outcome"] for r in records)
            correct, reject = outcomes.pop("correct", 0), outcomes.pop("reject", 0)
            changes = [(c["decisions"]["top"]["outcome"] == "correct",
                        c["decisions"][method]["outcome"] == "correct") for c in group]
            result[method] = dict(correct=correct, wrong=sum(outcomes.values()), reject=reject,
                                  errors=dict(outcomes), frames=sum(d["frames"] for d in records),
                                  gained=changes.count((False, True)), lost=changes.count((True, False)))
        return result

    groups = {pad+("_blind" if blind else ""):
              summarize([c for c in cases if tuple(c["job"][1:]) == (pad, blind)])
              for blind in (False, True) for pad in PADS}
    totals = summarize(cases)
    passed = not totals["narrow"]["wrong"] and groups["direct"]["narrow"]["correct"] >= 4
    return dict(totals=totals, by_layout=groups, passed=passed, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "verify"))
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    report = args.root/"summary.json"
    if args.action == "collect":
        args.root.mkdir(parents=True, exist_ok=False)
        for i, job in enumerate(jobs()):
            bench.write_xz(args.root/f"{i:03}.xz", capture(job))
    result = analyze([bench.read_xz(p) for p in sorted(args.root.glob("*.xz"))])
    if args.action == "collect":
        run.save(report, result)
    elif result != json.loads(report.read_bytes()):
        raise ValueError("thin-pad replay mismatch")
    print("thin development passed", result["passed"], result["totals"])


if __name__ == "__main__":
    main()
