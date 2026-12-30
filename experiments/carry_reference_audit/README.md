# alpha.34 · Carry reference freshness versus drift

[Protocol](PROTOCOL.md) · [Frozen hashes](frozen.sha256) · [prior alpha.33](https://github.com/lhh010/robot-grasp-sim/tree/cdf729d9af864e2d66cbc797218e199f3e1a05a1/experiments/lift_relative_aperture)

Base main `e95b67b50678ab0479a87e36acd17d4b0ca7fe1d`, not a merge of alpha.33. The aim is to obtain a more available, more recent reference opening, without mistaking a slowly closing gripper for a stable object. Four predeclared reference windows, no fit or controller change. Use only received noisy jaw openings, their source age and planned phase. Same stock warning times, trajectory, score and release outcomes.

## Fresh physical simulation and retrospective parity

48 fresh dev + 360 fresh independent holdout = **408 actual new MuJoCo simulations**. No substituted perception cases. Holdout groups: 31 unalarmed release failures, 186 releases, 142 old alarms, one early stop, zero perception rejects. Each is replayed in four channels, not four simulations. Original channel first bilateral supplement (an event earlier than gap1) occurs in 30 failures / 7 releases, zero old alarms. One unalarmed failed trajectory has no eligible supplement. Dev counts: 2/1 supplement, 48 actual; both references available, ranking 1.0 but extremely small. History: 288 alpha.33 contexts, 286 previously run (including two clean perception rejects), exact parity of group, event timing, source and lift reference against archived summary across all four masks; history is development only.

## Reference coverage and age

Original-channel independent supplement events:

| Reference window | Valid failed / total | Valid released / total | Median latest-source age failed / released | Median sample span failed / released |
|---|---:|---:|---:|---:|
| End of lift, 100 ms | 26/30 | 7/7 | 2382 / 2382 ms | 0.431 / 0.415 mm |
| Start of carry, 200 ms | 30/30 | 7/7 | 2202 / 2202 ms | 0.639 / 0.681 mm |
| End of carry, 100 ms | 28/30 | 6/7 | 882 / 882 ms | 0.452 / 0.587 mm |
| End of carry, 200 ms (primary) | 30/30 | 7/7 | 892 / 882 ms | 0.574 / 0.843 mm |

End-of-carry 200 ms restored all four missing references in the 37 supplement events, with zero loss; median reference age cut from about 2.38 s to 0.89 s (latest received source, not a guarantee of fresh object motion). In the prior alpha.33 combined dev/holdout, the same fixed window recovers all eight missing of 26 events. This is evidence of availability in these channels, not a guarantee under arbitrary carry-phase dropout. The imposed extra bursts are in the placement interval; they do not directly challenge reference acquisition during carry. No imputation. Current primary reference differs little from lift where both exist: median difference +0.003 mm in failures and +0.171 mm in releases, ranges [-0.439,0.554] and [-0.405,0.360] mm, respectively. Terminal carry span can be 2.88 mm in a failure, so median is not a proof of stability.

## Ranking, same complete cases

AUC here is descriptive ordering of failed vs released supplement cases (more negative relative aperture ranks a failure higher); it is not calibrated accuracy, a veto, or an action outcome. Same both-valid cases for each row:

| Window (original) | Complete failed / released | Lift AUC | Carry AUC | Improved / worsened / unchanged pair order |
|---|---:|---:|---:|---:|
| Start of carry 200 ms | 26 / 7 | .670 | .659 | 0 / 2 / 180 |
| End of carry 100 ms | 24 / 6 | .660 | .660 | 0 / 0 / 144 |
| End of carry 200 ms | 26 / 7 | .670 | .670 | 0 / 0 / 182 |

Primary available-case AUC .714 on 30/7 with four extra observations; it is not a paired .670→.714 accuracy gain. All 2,000 defined whole-seed bootstrap replicates give zero primary paired AUC difference because every pair's ordering is identical. This is descriptive, not proof of generalization. In the 145g cylinder subgroup, primary same-case AUC .974 on 11 failed/7 release, still overlaps and does not justify shape-dependent online features. In each 320/240/160 ms burst condition, primary paired AUC remains identical to lift (.712, .670, .670); coverage all eligible 36/37/37 cases; these are correlated channels, not independent repeats.

Counterexample in independent holdout: 36×38 mm 135g box, seed 8650115, failed with current opening 30.966 mm vs reference 35.639 mm (−4.673 mm). 50×49 mm 145g cylinder, seed 8650106, released despite −17.019 mm closure (32.535 vs 49.554). Thus single monotonic closure cutoff cannot separate events. Primary failure/release closure ranges [−43.79,−4.67] vs [−17.02,−5.17] mm. No threshold selected, no alarms removed.

**Conclusion:** longer, recent carry window improves observability (coverage and age), not same-case discrimination. Stable carry reference usually agrees with lift, suggesting closure may develop during placement; this association alone says nothing about causal mechanism. Next audit the actual delivered placement-phase closure chronology before first bilateral impact, including onset/interval uncertainties and gaps, and add carry-phase burst stress separately. Use independent fresh cohorts if designing a rule; do not select a threshold on this holdout. Preserve existing warning/controller/default.

## Reproduce

Linux CPU, EGL, MuJoCo 4.1.0, NumPy 2.5.5. From repository root:

```bash
python -m robot_grasp.so101.carry_reference_audit --split dev --read experiments/carry_reference_audit/dev --out /tmp/a34-dev
python -m robot_grasp.so101.carry_reference_audit --split holdout --read experiments/carry_reference_audit/holdout --out /tmp/a34-holdout
python -m unittest tests.test_carry_reference_audit -v
sha256sum -c experiments/carry_reference_audit/frozen.sha256
```

Omit `--read` to generate new physical trajectories in an empty output path. For history, obtain the prior immutable alpha.33 commit above and extract its experiment dev/holdout directories (without copying them into this branch), then run `python -m robot_grasp.so101.carry_reference_audit --split history --read /path/to/lift_relative_aperture --out /tmp/a34-history`. All 288 archival records and event-level old lift parity are verified. Raw trajectory shards numbered 000.xz etc.; derived per-context `cases.json.xz` has delivered reference packet source/value, timing, drift, span and results; `summary.json` contains counts, rank measures, and paired analyses. [Dev](dev/summary.json), [holdout](holdout/summary.json), [history](history/summary.json).

Regression: [final full suite](logs/final.log) 616/617 passing (all four new tests passed); identical pre-existing `tests.test_mug_thread.ThreadingTests.test_saved_policy_and_pairs` failure with max absolute difference 0.00401751 as the [pristine identical main test log from alpha.33](https://github.com/lhh010/robot-grasp-sim/blob/cdf729d9af864e2d66cbc797218e199f3e1a05a1/experiments/lift_relative_aperture/logs/base.log) (612/613). No new failing tests, not a green-suite claim. [Focused tests](logs/focused.log), [replay](logs/replay.log) verifies byte-identical summaries and case archives in all three cohorts. [Payload audit](logs/payload-audit.log) decodes and inventories every generated archive and its checksum; no external data or credentials.
