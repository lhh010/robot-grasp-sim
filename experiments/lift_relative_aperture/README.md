# alpha.33 · Relative lift opening (diagnosis only)

Base: `e95b67b50678ab0479a87e36acd17d4b0ca7fe1d` (alpha.32 and roadmap reference measurements). [Frozen protocol](PROTOCOL.md) and [hashes](frozen.sha256). Same unmodified stock MuJoCo trajectory; no new detection decision, motor command, threshold search, training, real hardware or default change.

## Cohorts

960 existing alpha.28–31 contexts are development history only, containing 956 actual executions, not counted as new simulations. Fresh dev 48/48 executions; frozen holdout 238/240 executions (two clean perception rejects). Thus **286 new physical simulations**, 288 requested distinct contexts. Each trace is replayed in four channel conditions, not four independent physical trials. Each replay checks prior alarm parity and the first delivered bilateral event against alpha.30. The holdout is 16 stock unalarmed release failures, 131 stock unalarmed releases, 91 prior-alarm cases, two rejects, zero early-stop cases. No prior alarm had an eligible earlier bilateral event.

## Result

For an event earlier than gap1 on the original channel, the historical table contains 71 failed and 12 released cases; fresh dev 4 and 1, fresh holdout 16 and 5. Reference unavailable in 4/16 failures and 2/5 releases on fresh holdout; do not silently discard these from the event denominator. Separation below uses precisely the same complete-case set in each row (lower value ranks unreleased higher; AUC 0.5 is chance, 1 is perfect ranking in that subset).

| Cohort/channel | Failure / release with all features | Raw opening | Last delta | Rate | Lift-relative mm | Lift-relative fraction |
|---|---:|---:|---:|---:|---:|---:|
| Historical original | 58 / 12 | .843 | .661 | .540 | .904 | .912 |
| Fresh dev original | 2 / 1 | 1.000 | .500 | .000 | 1.000 | 1.000 |
| Fresh holdout original | 12 / 3 | .667 | .583 | .361 | .833 | .694 |
| Holdout burst 320 ms | 12 / 2 | .875 | .792 | .208 | .917 | .875 |
| Holdout burst 240 ms | 12 / 3 | .667 | .583 | .361 | .833 | .694 |
| Holdout burst 160 ms | 11 / 3 | .667 | .636 | .394 | .879 | .727 |

These are descriptive ranks, not estimated accuracy or sensitivity for a deployed rule. In the original-channel holdout, reference-relative closure median was -20.05 mm for unreleased and -11.41 mm for released, with overlapping ranges [-43.09,-5.15] and [-15.21,-2.62] mm. A 58×60 mm 145 g box (8590100) failed despite only -5.15 mm relative closure, while a 35×37 mm 135 g cylinder (8590104) released despite -15.21 mm closure. A single monotonic cutoff cannot separate those events. The original reference is also 2.322–2.562 s old at the first failed event with valid reference. Rates alone performed poorly. For the 145 g cylinder subgroup, complete-case results are rank-perfect on only 3 failures / 2 releases; no claim of generalization. The low-predecessor subgroup is only 3 failures / 2 releases with complete signals. Different bursts are correlated replays, not independent replicate successes.

The roadmap three explicitly development-only cases (original channel, each prior delivered sample 20 ms earlier):

| Case | Result | Previous/current opening (mm) | Reference (mm) | Relative (mm) |
|---|---|---:|---:|---:|
| 53×54 cylinder 145 g 8460109 | released, false alarm | 51.571 / 50.152 | 52.454 | -2.302 |
| 48×47 cylinder 145 g 8450121 | failed | 15.118 / 13.422 | 47.223 | -33.801 |
| 43×42 cylinder 145 g 8450112 | failed | -0.107 / 0.109 | 42.305 | -42.196 |

Same seed 8450112 additionally has a different 54×53 cylinder in another context; it is not conflated with the third row. Negative noisy openings are retained, not clamped. Actual denominators and per-case packet/source/reference time, opening and outcomes are in [dev](dev/summary.json), [holdout](holdout/summary.json), and [historical replay](history/summary.json).

**Decision**: relative opening is worth further observational work, but scaling by object-independent measured lift opening does not remove overlap, and missing/stale reference matters. No alarm is canceled and no physical intervention is admitted. Next, predeclare an observable reference-coverage and freshness audit (carry-phase stable opening and uncertainty) with new independent cohorts, not tuning a threshold on these holdout counterexamples. Retain gap1 and bilateral fallback, unknown references explicit. Only consider intervention after independent discrimination and timing/risk validation.

## Reproduction

MuJoCo 4.1.0, NumPy 2.5.5, EGL on Linux. From repo root with its Python environment:

```bash
python -m robot_grasp.so101.lift_relative_aperture --split dev --read experiments/lift_relative_aperture/dev --out /tmp/alpha33-dev
python -m robot_grasp.so101.lift_relative_aperture --split holdout --read experiments/lift_relative_aperture/holdout --out /tmp/alpha33-holdout
python -m robot_grasp.so101.lift_relative_aperture --split history --out /tmp/alpha33-history
python -m unittest tests.test_lift_relative_aperture -v
sha256sum -c experiments/lift_relative_aperture/frozen.sha256
```

Omit `--read` with a fresh output path to rerun physical simulation (4 workers default). Archive all original stock rows including perception rejects. No change to existing simulator or model.

Validation: [pristine main](logs/base.log) 612/613 passing; [final](logs/final.log) 616/617 passing, same single pre-existing `tests.test_mug_thread.ThreadingTests.test_saved_policy_and_pairs` numerical discrepancy (max absolute difference 0.00401751). All four [new focused tests](logs/focused.log) pass. Three independent summary regenerations byte-identical ([log](logs/replay.log)), frozen hashes checked. No new test failures; not a blanket green-suite claim.
