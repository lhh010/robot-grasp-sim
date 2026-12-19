# v0.29: SO-101 cup rim contact is not a completed grasp

This is a MuJoCo experiment on the existing 1× cup with the existing symmetric
gripper in the SO-101 adapter. Both modes use the same learned adapt_15 actor,
noisy observations, goal, feedback, guard thresholds and zero external pulse.
The comparison is between the unchanged centered policy and that policy with
the pick TCP height fixed at 42 mm. The planner retains its default 7 mm of
clearance, so the override also sets the nominal place and release TCP to 49 mm.
Do not interpret the actor's unchanged `command.grasp_height_m` as the
commanded override; see `requested_waypoints_mm` and measured trace samples.

We chose 42 mm on six development fixtures (5020100–5020105) before running
12 previously unused paired fixtures (5050100–5050111). The development
pairing yielded 6/6 clean upright centered releases and 5/6 verified rim
handovers but 0/6 clean upright placements at 42 mm.

| Fixed holdout (12 scenes per mode) | Verified rim handover | Clean upright placement | Both |
| --- | ---: | ---: | ---: |
| Unchanged centered policy | 0/12 | 12/12 | 0/12 |
| 42 mm fixed TCP | 12/12 | 0/12 | 0/12 |

The detector uses passive, cup-local contact midpoint labels. "Rim" means
wall contact at or above +14 mm, not a separate lip collider. The handle and
bottom geom do not count as rim. Each jaw needs at least 80% of its summed
normal impulse on the upper band over the 30 samples before carry, including
at least 24 simultaneous loaded samples meeting the 80% requirement. This is
a **handover contact label**, not continuous retention or task success.
Full placement requires both the unchanged bench score and the independent
post-retreat upright/bottom support gate.

All 12 holdout rim trials lost both jaws before first desk load and before
scheduled opening, seven in carry and five in early placement. The passive
detector records the start of the first 10 consecutive sub-0.015 N frames on
both jaws after prior bilateral load. At that instant the simulated cup
bottom was about **98–108 mm** above the desk. Six trials ended with a collision
and six with the damage gate. The planned opening occurred with no cup held
in the six collision rows; the damage gate stopped the other six before
opening. A terminal release flag is not proof of a controlled release.
Opening above the table is not itself a failure: all 12 centered runs
finished cleanly. The dataset can supply positive *contact-phase* rim labels
and negative end-to-end outcomes. It does **not** provide successful rim
pick-and-place demonstrations, a learned grasp selector, or a hardware claim.

Run from the repository root with its existing Python dependencies and
checked-in actor weights:

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
python -m robot_grasp.so101.mug_rim_contact development --out replay/mug_rim_contact
python -m robot_grasp.so101.mug_rim_contact holdout --out replay/mug_rim_contact
python -m unittest tests.test_mug_rim_contact tests.test_mug_support_transfer tests.test_upright_mug_trial
```
