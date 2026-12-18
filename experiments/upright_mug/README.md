# v0.27: transferable handle contact is not an upright placement

[Cross-platform replay notes and Windows results](../REPRODUCIBILITY.md) · The figures below describe the archived runs.

A no-disturbance SO-101 simulation with the project's parallel gripper, not stock SO-101 hardware. The category and noise-perturbed pose are available to the policy. Ground truth is recorded for the evaluator only. The default grasp plan and historical score are unchanged.

## Conditions and acceptance

The body reference is the unchanged centered v0.26 trajectory. For all handle candidates, use a 139 mm hover and pick lift, 1.35 s close and 2.3 s lift, then the stock carry and release geometry. Retain the original learned 50 Hz controller and limits. Compare 15 combinations: lateral offsets of +18/+22/+25/+28/+31 mm toward the estimated handle side, and pick heights of −4/0/+6 mm relative to the learned height. Changing pick height does not change the release target. These are combinations, not an attribution study of timing or offsets individually.

- A verified handle carry has at least 24/30 simultaneous loaded handle-contact frames in the final 60 ms before handover and at least 80% handle normal impulse per finger. Contact alone is not success.
- The separate upright gate requires opening, a 100 ms stable window at the end of retreat, tilt ≤15°, angular speed <0.15 rad/s, the inherited position/height/linear-velocity limits, bottom support >0.05 N and at least 80% of desk normal load, and no sustained jaw load (each sample <0.01 N total). A successful full handle task must pass legacy scoring, this gate and the actual handle contact check.
- A physically side-lying evaluator fixture satisfies the legacy pose-only checks but fails the new gate. The upright fixture and actual centered grasp pass. See [evaluator controls](evaluator_controls.json); the static fixtures are not completed grasp runs.

## Paired results

On [four development fixtures](development.json), body grasp was 4/4 upright. None of the 60 handle-target trials finished upright (39 damage and 21 collision under the original outcome classification). Eight reached verified handle carry. No geometry was promoted. +31 mm at the learned height was frozen for a diagnostic audit only because it had the most verified handle contacts in development (4/4).

On [12 fresh paired fixtures](holdout.json):

| Target | Verified handle carry | Clean upright placement | Failure reason |
|---|---:|---:|---|
| Centered body | 0/12 | **12/12** | None |
| +31 mm diagnostic | **4/12** | **0/12** | 11 damage, 1 collision |

The four verified handle carries ended their carry phase tilted approximately 78–90°. This motivates changing how the cup is supported or reoriented, not increasing grip force. There was no stronger pulse, no change to the default, and no evidence yet of an upright handle placement on these fixtures.

## Reproduce

```powershell
python -m robot_grasp.so101.upright_mug_trial development --out __pycache__/upright_mug
python -m robot_grasp.so101.upright_mug_trial holdout --out __pycache__/upright_mug
python -m robot_grasp.so101.mug_upright_gate
python -m unittest tests.test_upright_mug_trial tests.test_mug_footprint tests.test_hover_reachability
```
