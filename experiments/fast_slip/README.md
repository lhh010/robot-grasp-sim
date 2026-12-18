# v0.24: fast slip correction under a controlled pulse

[Cross-platform replay notes and Windows results](../REPRODUCIBILITY.md) · The figures below describe the archived runs.

This opt-in SO-101 bench asks whether a small, fast correction helps the water bottle and mug, the two v0.22 categories with zero passes at 1 N in the original test set. It is not a new default policy or a hardware prescription. The base model and arm path are unchanged: the assay uses the original v0.22 stock path, not the v0.23 low-hover fallback.

## Comparison

Both controllers have the same v0.21 `adapt_15` grasp geometry, nominal effort, pre-handover force guard, and dynamics state at the handover. Start the 180 ms tangential downward pulse at the same qualifying carry tick on both sides. Zero dose still enables the candidate at that tick. The published 50 Hz learned controller runs after the handover in both conditions. The candidate adds a small slip-speed residual at the 2 ms simulator step, only while carrying and both fingers still read more than 0.015 N. The increment is limited to 0.07 N of **commanded effort**, tapers as measured peak normal load approaches 0.81 N, and respects an effort ceiling of 0.65 N. This is **not** a guarantee that contact force remains below the 0.85 N damage threshold. It reads contact signals, not true object pose or pulse dose. The known handover is an assay feature, not a demonstrated real-world trigger.

Report full pick-transfer-release, the original collision flag, damage, and load-bearing object-to-desk contact during carry. Loss of both fingers means each falls below 0.015 N for at least 10 consecutive simulator steps during carry after handover. A trial that ends in damage before that duration isn't evidence of stable grip; a reduced count of observed slip events can instead reflect early termination.

- Development: the eight former v0.22 held-out seeds, now used for tuning. Three fast residuals and the original controller were explored; the smallest tested cap was frozen before the new holdout.
- Holdout: 20 previously unused fixture seeds, two object categories, three pulse doses (0, 0.65 and 1 N), and two controllers. Each dose uses the same seed and action within a pair. Across objects/doses the same 20 fixtures are reused. Count ineligible scenes in full-task totals; compare contact event timing only when the pulse is triggered.
- This does not vary the contact material, shape family, hardware or grip approach. It tests whether actuator timing at this simulated force level is useful, not whether grip force alone can handle arbitrary loads.

## Run

```powershell
python -m robot_grasp.so101.fast_slip --split development --workers 4 --out __pycache__/fast_slip/development.json
python -m robot_grasp.so101.fast_slip --split holdout --workers 4 --out __pycache__/fast_slip/holdout.json
python -m unittest tests.test_fast_slip tests.test_slip_stress
```

## Results on the frozen holdout

| Item / pulse | Full placements, learned → fast | Collision flags | Loaded desk contact during carry | Damage |
|---|---:|---:|---:|---:|
| Bottle / 0 N | 20/20 → 20/20 | 0 → 0 | 0 → 0 | 0 → 0 |
| Bottle / 0.65 N | 20/20 → 20/20 | 0 → 0 | 0 → 0 | 0 → 0 |
| Bottle / 1 N | 0/20 → 0/20 | 16 → 17 | 16 → 17 | 4 → 3 |
| Mug / 0 N | 19/20 → 19/20 | 0 → 0 | 0 → 0 | 1 → 1 |
| Mug / 0.65 N | **11/20 → 19/20** | 6 → 0 | 6 → 0 | 4 → 1 |
| Mug / 1 N | 0/20 → 0/20 | 15 → 15 | 15 → 15 | 5 → 5 |

All pairs triggered. At 0.65 N for the mug, eight baseline failures became passes and none went the other way. There were five baseline rows whose final reason was collision, but six rows flagged collision; one hit the damage criterion as well. The residual did **not** rescue either item at 1 N. Among pairs in which both controllers eventually lost both fingers during carry, the delay was only 11 ms for bottles (14 such pairs) and 6 ms for mugs (11), compared with a 180 ms pulse. The 1 N bottle row actually has one additional desk hit. Given the dose-specific trade-off and the assay handover, keep this as an experiment. Investigate contact geometry or a lower-risk placement response rather than assuming extra force will scale.

[Development](development.json) and [holdout](holdout.json) include per-fixture results. The published v0.22 learned comparator was reproduced exactly in all 48 relevant development rows.
