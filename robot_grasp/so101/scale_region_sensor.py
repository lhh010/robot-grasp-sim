"""Replayable spatial weighing from SO-101 approach contacts on a rigid desk."""
from math import isclose, isfinite

import mujoco as mj
import numpy as np

from robot_grasp.so101 import descent_timing, edge_independent, rigid_drive, table_scale
from robot_grasp.so101.ordered_tactile import Surface110, Surface120
from robot_grasp.vision import novel_depth_proposals as vision

CENTER = vision.CAM[:2]
HALF_M = .036
TRIALS = {1.: rigid_drive.Trial, 1.10: Surface110, 1.20: Surface120}


def desk_contacts(model, data, desk):
    """World x, y (m) and signed gravity-axis reaction (g), regardless of source."""
    gravity = model.opt.gravity
    factor = 1000 / float(gravity @ gravity)
    force = np.empty(6)
    contacts = []
    for i, c in enumerate(data.contact):
        if c.efc_address < 0 or desk not in c.geom:
            continue
        mj.mj_contactForce(model, data, i, force)
        world = c.frame.reshape(3, 3).T @ force[:3]
        sign = 1 if c.geom[0] == desk else -1
        grams = sign * float(world @ -gravity) * factor
        contacts.append([float(c.pos[0]), float(c.pos[1]), grams])
    reference = table_scale.support(model, data, desk)
    if not isclose(sum(c[2] for c in contacts), reference, rel_tol=1e-12, abs_tol=1e-9):
        raise ValueError("whole-desk support mismatch")
    return contacts


def region_trace(contacts):
    """Sum within each solve, then average ten solves, including empty steps."""
    if not contacts or len(contacts) % 10:
        raise ValueError("incomplete approach packets")
    x0, y0 = CENTER
    local, full = [], []
    for step in contacts:
        inside = total = 0.
        for x, y, grams in step:
            if not all(map(isfinite, (x, y, grams))):
                raise ValueError("nonfinite desk contact")
            total += grams
            if x0 - HALF_M <= x <= x0 + HALF_M and y0 - HALF_M <= y <= y0 + HALF_M:
                inside += grams
        local.append(inside)
        full.append(total)

    def packets(values):
        return np.asarray(values).reshape(-1, 10).mean(axis=1).tolist()

    return packets(local), packets(full)


def simulate(args, parity=False):
    baseline = TRIALS[args[-1]]

    class Observer(baseline):
        def measure_grip(self, obs, paths, mode):
            self.desk_trace = []
            run = super().measure_grip(obs, paths, mode)
            run["desk_trace"] = self.desk_trace
            return run

        def contact_sample(self, phase):
            result = super().contact_sample(phase)
            if phase == "approach":
                self.desk_trace.append(desk_contacts(self.m, self.d, self.desk))
            return result

    row = descent_timing.simulate(args[:6], Observer, ("drive95",))
    result = dict(args=args, status=row["decision"]["status"], candidate=row["decision"]["candidate"],
                  depth=row["frames"][0],
                  frames=[edge_independent.sha(edge_independent.decode(x)) for x in row["frames"]])
    if not row["results"]:
        return result
    arm = row["results"]["drive95"]
    result.update(gate=arm["status"], path_hash=arm.get("path_hash"))
    if arm["status"] != "admitted":
        return result
    run = descent_timing.run_of(row, "drive95")
    rigid_drive.verify(run, run, "drive95")
    contacts = run.pop("desk_trace")
    plan = run["intervention"]["planned"]
    if len(contacts) != plan["approach"]:
        raise ValueError("approach clock mismatch")
    for name, mu in (("box_finger", args[-1]), ("box_desk", 1.6)):
        if run["contacts"].get(name, 0) and run["mixed"].get(name) != mu:
            raise ValueError("surface mismatch")
    local, full = region_trace(contacts)
    result.update(contacts=contacts, scale=local, full=full, plan=plan, mixed=run["mixed"],
                  drive100=run["drive100"], trajectory=run["trajectory"],
                  outcome=descent_timing.outcome(run))
    if parity:
        base = descent_timing.simulate(args[:6], baseline, ("drive95",))
        if row != base:
            raise ValueError("observer changed execution")
        result["parity"] = True
    return result
