"""Test a bounded, less-shrunk azimuth correction from the measured v0.44 probes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from robot_grasp.robots import continuous_transfer as ct
from robot_grasp.robots import transfer_ppo as baseline
from robot_grasp.so101 import azimuth_support as az

SEEDS = tuple(range(5570100, 5570112))
INPUT = ct.ROOT / "experiments" / "so101_azimuth_support" / "probe_rollouts.json"
MAX_DELTA = .20
YAW_PRIOR_CURVATURE = .34


def estimate(probes, diagnostics):
    fixtures = {(r["item"], r["seed"]): ct.context_row(r)[1][2] for r in probes}
    fits = []
    for draw in range(3):
        rows = [r for r in diagnostics if r["draw"] == draw]
        x, d, bounds, hard = [], [], {}, []
        for r in rows:
            item = r["item"]
            aa, bb = (fixtures[item, r[k]["seed"]] for k in ("a", "b"))
            bounds[item] = tuple(sorted((float(aa), float(bb))))
            x.append(bb-aa)
            d.append(r["changes"]["measured_residual_slope"])
            hard.append(item in ("bottle", "mug") and
                        any(r[k]["seed"] == 4250102 for k in ("a", "b")))
        if set(bounds) != set(ct.ITEMS) or len(rows) != len(ct.ITEMS):
            raise ValueError("Unexpected heading fit pairs")
        x, d = np.asarray(x), np.asarray(d)
        l2 = float(x @ x)
        if l2 <= 0:
            raise ValueError("No observable heading contrast")
        numerators = x * d
        fit = dict(beta=float(numerators.sum() / (2*l2)), ridge=l2, bounds=bounds,
                   numerator=float(numerators.sum()), hard_numerator=float(numerators[hard].sum()),
                   beta_without_hard_contributions=float(numerators[np.logical_not(hard)].sum() / (2*l2)))
        fits.append(fit)
    return fits


def adjust(ctx, item, action, fit, source, local):
    """Adjust only azimuth, leaving the other three coordinates untouched."""
    lo, hi = fit["bounds"][item]
    heading = float(ctx[1][2])
    observed = float(np.clip(heading, lo, hi))
    gradient = fit["beta"] * (observed - (lo+hi)/2)
    probe = np.repeat(np.asarray(action)[None, :], 3, axis=0)
    probe[:, 0] = [-1., 0., 1.]
    score = ct.features(ctx, probe) @ source + ct.features(ctx, probe, local=True) @ local
    curvature = max(YAW_PRIOR_CURVATURE, YAW_PRIOR_CURVATURE - (score[0]+score[2]-2*score[1]))
    delta = gradient / curvature
    modified = np.array(action, copy=True)
    limited = float(np.clip(delta, -MAX_DELTA, MAX_DELTA))
    modified[0] = np.clip(action[0] + limited, -1, 1)
    return modified, dict(delta_deg=20*float(modified[0]-action[0]),
                          proposed_deg=20*delta, cap_hit=bool(abs(delta)>MAX_DELTA),
                          heading_clamped=observed!=heading,
                          action_bound_hit=bool(abs(action[0]+limited)>1.))


def evaluate(job):
    item, seeds, weights, fits = job
    continuous = ct.ContinuousTrial(ct.TARGET, item)
    discrete = ct.Trial(ct.TARGET, item)
    models = baseline.load_models()
    rows = []
    for seed in seeds:
        continuous.reset(seed, True)
        obs = continuous.observe()
        ctx = ct.context(ct.TARGET, item, obs["pick_xy_m"], obs["yaw_deg"])
        chosen = {m: (ct.infer(ctx, weights, m), {}) for m in ("zero", *[k for k in weights if k!="source"])}
        for i, fit in enumerate(fits):
            mode = f"yaw_nopose_{i}"
            a, diagnostic = adjust(ctx, item, chosen[mode][0], fit, weights["source"], weights[mode])
            chosen[f"bounded_{i}"] = (a, diagnostic)
        for name, (action, extra) in chosen.items():
            continuous.reset(seed, True)
            rows.append(dict(continuous.evaluate(action), **extra, mode=name))
        discrete.reset(seed, True)
        decisions = {m: baseline.choose(discrete, m, models) for m in az.BASE_MODES}
        for choice in sorted(set(decisions.values())):
            discrete.reset(seed, True)
            list(discrete.run(baseline.GRIPS[choice]))
            rows.extend(dict(discrete.score, mode="v020_" + m, grip_N=baseline.GRIPS[choice])
                        for m, index in decisions.items() if index==choice)
    print(item, seeds, len(rows), flush=True)
    return rows


def validate(rows):
    modes = {"zero", *("v020_" + m for m in az.BASE_MODES),
             *(f"{base}_{i}" for base in ("bounded","yaw_pose","yaw_nopose","archived_pose") for i in range(3))}
    index = {(r["item"],r["seed"],r["mode"]): r for r in rows}
    expected = {(i,s,m) for i in ct.ITEMS for s in SEEDS for m in modes}
    if len(index) != len(rows) or index.keys() != expected:
        raise ValueError("Unexpected or missing evaluation keys")
    fixtures = {}
    for r in rows:
        key = (r["item"], r["seed"])
        fixture = (r["start"],r["yaw"],r["pose_error_m_deg"])
        if r["robot"] != ct.TARGET or fixtures.setdefault(key,fixture)!=fixture:
            raise ValueError("Unequal fixture or test robot")
    for item in ct.ITEMS:
        for seed in SEEDS:
            for i in range(3):
                a = index[item,seed,f"bounded_{i}"]["action"]
                b = index[item,seed,f"yaw_nopose_{i}"]["action"]
                if a[1:]!=b[1:] or abs(a[0]-b[0])>MAX_DELTA+1e-12:
                    raise ValueError("Out-of-scope command modification")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--fits-out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    source, archived, probes = [json.loads(path.read_text(encoding="utf-8"))
                                for path in (ct.OUT/"source.json", ct.OUT/"support.json", INPUT)]
    weights, diagnostics = az.fit_probes(source, archived, probes)
    fits = estimate(probes, diagnostics)
    args.fits_out.parent.mkdir(parents=True, exist_ok=True)
    ct.write_json(args.fits_out, fits)
    jobs = [(i, SEEDS[j:j+3], weights, fits) for i in ct.ITEMS for j in range(0, len(SEEDS), 3)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for seq in pool.map(evaluate, jobs) for r in seq]
    validate(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ct.write_json(args.out, rows)


if __name__ == "__main__":
    main()
