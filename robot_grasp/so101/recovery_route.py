"""R4b: separate perception recovery from route permission, without default changes."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch
import json
import numpy as np
from robot_grasp.so101 import fresh_observation as fresh

yaw, depth = fresh.yaw, fresh.depth
SEEDS = {"dev": tuple(range(5801000, 5801004)), "holdout": tuple(range(5800100, 5800112))}
MODES = ("clean", "stop", "unrestricted", "restricted", "persistent")
FLAGS = fresh.FLAGS


class RouteGate:
    """Per-execution permission; never use true obstacle geometry."""
    def __init__(self, restricted):
        self.restricted = restricted
        self.observer = None
        self.allowed = False
        self.skipped_extra = 0
        self.lanes = []
        self.blocked_steps = 0

    @property
    def recovered(self):
        return self.restricted and self.observer.audit["decision"] == "retry"

    def plan(self, actual, probe, est, box, action, angles, full=False):
        if self.recovered and tuple(angles) == yaw.YAW:
            self.skipped_extra += 1
            return {}, {}
        return actual(probe, est, box, action, angles, full)

    def lane(self, actual, env, c, s, est, action, name, key, rows, paths):
        o = self.observer
        self.allowed = bool(o.authorized and key is not None)
        if self.allowed and self.recovered:
            status = o.audit["result"]["fit"][0]
            if status == "empty":
                self.allowed = key == "0,0"
            else:
                self.allowed = key in rows and rows[key]["yaw_deg"] in yaw.wrist.CANDIDATES and yaw.eligible(rows[key])
        category = ("perception_refused" if not o.authorized else
                    "route_refused" if key is None else
                    "empty_direct" if o.audit["result"]["fit"][0] == "empty" else
                    "original_screened" if key in rows and rows[key]["yaw_deg"] in yaw.wrist.CANDIDATES else
                    "extra")
        before = o.commands
        try:
            if key is not None and not self.allowed:
                raise RuntimeError("selected route not permitted")
            result = actual(env, c, s, est, action, name, key, rows, paths)
            return result
        finally:
            self.lanes.append(dict(name=name, key=key, category=category, allowed=self.allowed,
                                   steps=o.commands-before))
            self.allowed = False

    def step(self, actual, *args, **kwargs):
        if not self.observer.authorized or not self.allowed:
            self.blocked_steps += 1
            raise RuntimeError("arm step without perception and route permission")
        return self.observer.step(actual, *args, **kwargs)


def run_mode(item, weights, mode):
    gate = RouteGate(mode != "unrestricted")
    obs_mode = "retry" if mode in ("unrestricted", "restricted") else mode
    with ExitStack() as stack:
        def observe(env, renderer, c, seed):
            gate.observer = fresh.Observer(env, renderer, c, seed, obs_mode)
            stack.enter_context(patch.object(env.arm, "step", partial(gate.step, env.arm.step)))
            return gate.observer.run()
        stack.enter_context(patch.object(depth, "observe_pose_and_box", observe))
        stack.enter_context(patch.object(yaw, "plan", partial(gate.plan, yaw.plan)))
        stack.enter_context(patch.object(yaw, "lane", partial(gate.lane, yaw.lane)))
        out = yaw.job(item, weights, "holdout")
    o = gate.observer
    o.audit.update(total_arm_steps=o.commands, route_calls=gate.lanes,
                   skipped_extra=gate.skipped_extra, blocked_step_calls=gate.blocked_steps)
    if not o.authorized and (o.commands or any(l["attempted"] for l in out["lanes"].values())):
        raise RuntimeError("refused observation attempted motion")
    if sum(l["steps"] for l in gate.lanes) != o.commands or gate.blocked_steps:
        raise RuntimeError("unaccounted physical steps")
    if any(l["steps"] for l in gate.lanes if not l["allowed"]):
        raise RuntimeError("refused route attempted motion")
    return out, o.audit


def run_one(item, weights):
    c, seed = item
    reference = yaw.job(item, weights, "holdout")
    lanes = {"reference": fresh.compact(reference)}
    audits = {}
    parity = {}
    for mode in MODES:
        out, audit = run_mode(item, weights, mode)
        lanes[mode], audits[mode] = fresh.compact(out), audit
        if mode in ("clean", "unrestricted"):
            parity[mode] = out == reference
        if mode == "restricted":
            original_candidates = {k: v for k, v in reference.get("candidates", {}).items()
                                   if v["yaw_deg"] in yaw.wrist.CANDIDATES}
            parity[mode] = (out.get("baseline") == reference.get("baseline") == out.get("extension")
                            and out.get("estimate") == reference.get("estimate")
                            and out.get("action") == reference.get("action")
                            and out.get("candidates", {}) == original_candidates
                            and out["lanes"]["baseline"] == reference["lanes"]["baseline"]
                            and out["lanes"]["extension"] == dict(reference["lanes"]["baseline"], mode="extension"))
    return dict(case=c.name, seed=seed, obstacle=bool(c.scene.neighbor), lanes=lanes, audits=audits, parity=parity)


def summary(rows, split):
    wanted = {(c.name, s) for c in yaw.old.CASES for s in SEEDS[split]}
    if len(rows) != len(wanted) or {(r["case"], r["seed"]) for r in rows} != wanted:
        raise ValueError("incomplete cohort")
    modes = ("reference", *MODES)
    overall = {m: Counter() for m in modes}
    cases = {c.name: {m: Counter() for m in modes} for c in yaw.old.CASES}
    checks = Counter()
    changes = []
    for r in rows:
        ref = r["lanes"]["reference"]["lanes"]
        stop = r["lanes"]["stop"]["lanes"]["extension"]
        unrestricted = r["lanes"]["unrestricted"]["lanes"]["extension"]
        restricted = r["lanes"]["restricted"]["lanes"]["extension"]
        checks.update({k + "_parity_fail": not v for k, v in r["parity"].items()})
        for m in modes:
            out = r["lanes"][m]
            l = out["lanes"]["extension"]
            counts = dict(n=1, attempted=l["attempted"], strict=l["strict_body_clean"],
                          rescue_vs_stop=l["strict_body_clean"] and not stop["strict_body_clean"],
                          regression_vs_original=ref["baseline"]["strict_body_clean"] and not l["strict_body_clean"])
            counts.update({f: bool(l.get(f)) for f in FLAGS})
            counts.update({"new_vs_stop_" + f: bool(l.get(f)) and not bool(stop.get(f)) for f in FLAGS})
            if m != "reference":
                a = r["audits"][m]
                fit = a["result"]["fit"]
                actual_frames = sum(len(t["frames"]) for t in a["attempts"])
                frames = [[fresh.Frame(**f) for f in t["frames"]] for t in a["attempts"]]
                fresh_ok = all(fresh.valid_frames(f, frames[i-1] if i else None) for i, f in enumerate(frames))
                counts.update(authorized=a["authorized"], refused=not a["authorized"],
                              captures=actual_frames, retry=len(frames)==2, skipped_extra=a["skipped_extra"],
                              stale=not fresh_ok, state_changed=a["initial_state"]!=a["final_state"],
                              pre_steps=a["observation_steps"], blocked_steps=a["blocked_step_calls"],
                              refused_steps=sum(v["steps"] for v in a["route_calls"] if not v["allowed"]),
                              false_empty=bool(a["authorized"] and r["obstacle"] and fit and fit[0]=="empty"))
                if not a["authorized"]:
                    counts["perception_refused"] = 1
                    counts["refused_steps"] += a["total_arm_steps"]
                elif a["route_calls"]:
                    # On shared baseline/extension route the original lane is copied; otherwise
                    # the extension call is last. No diagnostic motion is permitted in this split.
                    call = a["route_calls"][-1]
                    counts[call["category"]] = 1
                else:
                    counts["no_route_call"] = 1
                if m in ("clean","restricted","unrestricted"):
                    checks.update({m+"_wrong_decision": a["decision"] != ("first" if m=="clean" else "retry")})
            overall[m].update(counts)
            cases[r["case"]][m].update(counts)
        changes.append(dict(case=r["case"], seed=r["seed"],
                            extension_success_intentionally_refused=bool(unrestricted["strict_body_clean"] and not restricted["attempted"]),
                            hazards_prevented=[f for f in FLAGS if unrestricted.get(f) and not restricted.get(f)],
                            recovered_hazards=[f for f in FLAGS if restricted.get(f)]))
    valid = not any(checks.values()) and all(not overall[m][f] for m in MODES for f in
          ("stale","state_changed","pre_steps","blocked_steps","refused_steps","false_empty"))
    safe = all(not overall[m]["authorized"] and not overall[m]["attempted"] for m in ("stop","persistent"))
    r = overall["restricted"]
    passed = valid and safe and r["rescue_vs_stop"] >= 1 and not r["regression_vs_original"] and not any(r["new_vs_stop_"+f] for f in FLAGS)
    return dict(overall=overall, cases=cases, checks=checks, changes=changes, admit=bool(passed))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=SEEDS)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--dev-summary", type=Path)
    p.add_argument("--read", type=Path, nargs="+")
    a = p.parse_args()
    if a.split=="holdout" and (a.dev_summary is None or not json.loads(a.dev_summary.read_text())["admit"]):
        p.error("holdout requires admitted frozen development")
    a.out.mkdir(parents=True, exist_ok=True)
    if a.read:
        rows = [r for f in a.read for r in yaw.old.read(f)]
    else:
        with np.load(yaw.base.OUT/"actors.npz", allow_pickle=False) as f:
            fn = partial(run_one, weights=dict(f))
        with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
            rows = list(pool.map(fn, [(c,s) for s in SEEDS[a.split] for c in yaw.old.CASES]))
        yaw.base.write_json(a.out/"rows.json", rows)
    yaw.base.write_json(a.out/"summary.json", summary(rows, a.split))


if __name__=="__main__":
    main()
