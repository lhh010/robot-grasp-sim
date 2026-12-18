# v0.31: 50 Hz shadow warnings for SO-101 mug retention

This is a warning-only study. The stock simulated Parallel80, learned action,
trajectory, friction, feedback and guards are unchanged. No alert changes the
robot path, and no alerted run is counted as a rescue. Tested the standard
body target, 36 and 38 mm borderline heights, and the earlier 42 mm rim target
on the same layouts, with no external disturbance.

## Protocol

- Develop on 5020100–5020105 and 5080108 (a known body failure used as a
  development counterexample). Freeze thresholds, then replay 5110100–5110111,
  a new fixture-disjoint holdout with 48 paired trajectories.
- Sample during carry and descent at 50 Hz. The causal score uses five samples
  spanning 80 ms, reset at the phase boundary. Gap-only measures jaw closure
  over this window. The simulated tactile comparison uses median slip proxy
  and low bilateral load. Neither uses fixture ID, target height, cup pose,
  or end-of-rollout information. This is not a claim about real SO-101 sensing.
- Count a loss only when sustained two-jaw force loss occurs before desk load
  and scheduled opening. Score warnings among trajectories with both jaws
  loaded at the first carry sample. One holdout rim-target miss never met this
  eligibility gate. Excluding it does not count it as a success.
- Choose a threshold maximizing warnings at least 100 ms early subject to no
  more than 10% false alarms on successful development controls. The gap
  threshold was 0.50 mm (2/15 early, 1/10 false alarms). No candidate tactile
  threshold met the limit, so that rule abstains, not a trained detector. The
  deliberately target-aware “reject 42 mm” comparator is a heuristic, not a
  sensor-based detector.

## Fresh results

| Rule | At least 20 ms early | At least 50 ms early | At least 100 ms early | False alarms on upright successes |
| --- | ---: | ---: | ---: | ---: |
| Gap, 0.50 mm | 1/26 | 1/26 | 1/26 | 2/21 |
| Tactile calibration abstains | 0/26 | 0/26 | 0/26 | 0/21 |
| Reject 42 mm at carry entry | 11/26 | 11/26 | 11/26 | 0/21 |

The gap rule detected one of eight losses at 38 mm and none of seven at 36 mm
or 11 at 42 mm, while falsely warning on two successful centered body grasps.
The reject-42 comparator catches no borderline failures and works here only
because the 42 mm target never placed upright in these scenes. The results
do not support enabling automatic retries from these sensors/rules alone.
The thresholds and archived outcomes are specific to this small simulation.

## Reproduce

From the repository root, using the existing model assets and actor weights:

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
python -m robot_grasp.so101.mug_retention_shadow development --out replay/mug_retention_shadow
python -m robot_grasp.so101.mug_retention_shadow holdout --out replay/mug_retention_shadow
python -m unittest tests.test_mug_retention_shadow tests.test_mug_rim_contact
```

Compare records by scene seed and target height. Per-rollout JSON records the
first alert and lead for each rule without claiming an intervention.
