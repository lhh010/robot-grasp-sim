# alpha.35 · Received placement closure chronology and carry-only loss

[Protocol](PROTOCOL.md) · [Frozen hashes](frozen.sha256) · [prior alpha.34](https://github.com/lhh010/robot-grasp-sim/tree/2c350c8267dd2d9b1897902b7c994a39c32a1b44/experiments/carry_reference_audit)

Based on main `e95b67b50678ab0479a87e36acd17d4b0ca7fe1d` (alpha.34 independent, not merged). Compare observed closing relative to fixed carry-last-200-ms median and paired carry-only dropout, not an alarm, veto, action, change to controller, or a new learned score. Primary 3 mm derives from existing loss detection scale; 10 mm is prespecified descriptive sensitivity, neither selected on holdout. Keep stock physical outcome, source 20 ms, delivery 40 ms, first usable next 2 ms, cap before stock abort or scheduled opening. No shape/mass/true-pose input. First observed qualifying packet has a last prior received nonqualifying bound (when available); cannot infer physical onset or persistence across missing samples.

## Cohorts and coverage boundary

48/48 new dev actual; holdout 288/360 actual. **336 new physical simulations**, plus 72 clean perception rejects, explicitly retained in the 360 holdout denominator, no replacements. All rejects are the 60×59 mm geometry (36 box, 36 cylinder, both masses/seeds), `missing_proposal`, frame 2. This is a separate perception boundary, not release failure or proof of IK infeasibility. Other dimensions executed all 288. Of holdout actual: 20 stock unalarmed release failures, 153 stock releases, 115 stock existing alarms, zero early. Historic 408 alpha.34 physical rows are development-only, original/placement-burst event timing, force, opening, and carry/lift reference parity exact against old per-case archive. No new historical physics. Four old delivery lanes plus two carry-only masks are replays of each same stock episode, not independent trials.

## First received evidence, original channel

Before first bilateral impact (or cap if none), all failure/release cases counted, not only bilateral-supplement candidates.

| Fixed observational closure | Group | Strictly earlier than bilateral | Same packet, zero lead | No bilateral but qualifies | No prior qualifying / no bilateral nonqualifying | Ref missing |
|---|---|---:|---:|---:|---:|---:|
| 3 mm | 20 failed | 15 | 3 | 2 | 0 | 0 |
| 3 mm | 153 released | 5 | 4 | 1 | 142 | 1 |
| 10 mm | 20 failed | 11 | 2 | 2 | 5 | 0 |
| 10 mm | 153 released | 2 | 2 | 0 | 148 | 1 |

For the 18 failed cases with bilateral events, 15 have earlier 3 mm evidence (13 at least 60 ms earlier); 3 same-packet no advance. All 20 failures qualify by cap, including two with no bilateral supplement at all: cylinders 50×51 mm seed 8750114 and 55×57 mm seed 8750112, 145g, 3 mm evidence 348/588 ms before scheduled opening versus gap1 148/128 ms. These are earlier observations, not successful actions. Three same-packet cases: boxes 37×39 mm/135g/8750105, 45×43 mm/135g/8750114, 55×57 mm/145g/8750100 (208/268/308 ms before opening), no extra lead. Among earlier failure bilateral hits, median usable advance 160 ms, range 20–800 ms. The 20 first failure crossings have a prior observed nonqualifying sample; bracket width 20–280 ms, median 50 ms. None is left-censored on first received placement packet. In the 115 existing-stock-alarm cases, 81 qualify before/at old stock abort, 40 at least 60 ms earlier, median advance 58 ms among hits, six already qualify on their first received placement observation (no lower bound). Do not infer physical onset from a bracket or fill a missing packet.

Considering earlier than **earliest existing gap1 or bilateral** rather than bilateral alone:

| Condition | Failures, earlier / >=60 ms | Released, earlier / >=60 ms | Missing existing supplemental warning but extra closure evidence (failed / released) |
|---|---:|---:|---:|
| original, 3 mm | 17 / 15 of 20 | 6 / 3 of 153 | 0 / 0 |
| original, 10 mm | 13 / 11 of 20 | 2 / 0 of 153 | 0 / 0 |
| placement burst 320 ms, 3 mm | 15 / 15 | 4 / 2 | 0 / 2 |
| placement burst 240 ms, 3 mm | 15 / 13 | 6 / 3 | 2 / 0 |
| placement burst 160 ms, 3 mm | 17 / 15 | 6 / 3 | 0 / 0 |

Thus earlier closure also occurs in successful releases. Even the prespecified larger sensitivity level advances two successful releases by 20 or 40 ms. The apparent 10 mm zero >=60 ms release count does not establish safe veto or permission to select a rule; no actual intervention or acceptance test. Dev original 3 mm reaches all five failures >=60 ms earlier but one of 24 released gets an extra 40 ms advance; historical development 26/33 and 4/209 >=60 ms. All 72 clean perception rejects contribute no physical evidence, not silently replaced.

## Paired carry-only burst

Delete five scheduled carry-source slots from the early or late half of the final 200 ms carry segment, before replaying exactly the same placement packets. All original placement packet lists, first bilateral, gap1 and combined warning timings are checked unchanged for each row, including no-event cases. Only ref availability/value can change; no physics change.

| Lane | Valid carry ref, failed/20 | Valid carry ref, released/153 | 3 mm >=60 ms before earliest existing gap1/bilateral, failed | Same, released |
|---|---:|---:|---:|---:|
| original | 20 | 152 | 15 | 3 |
| carry early five slots lost | 17 | 130 | 12 | 3 |
| carry late five slots lost | 16 | 138 | 11 | 3 |
| early pressure, explicitly use valid lift fallback if carry unavailable | 20 | 150 | 15 | 3 |
| late pressure, same fallback | 20 | 151 | 15 | 3 |

Original carry reference lost in three/four failure cases and 22/14 previously valid releases (other already-missing stays missing). Lift fallback restores all original 15 ≥60 ms failure observations in both stress lanes, not every success reference (3/2 remain unknown), no extra >=60 ms release counts beyond original three. Exact first-packet or lead equality is not claimed for the fallback. Old alarm group primary coverage 90/115→81/115 both lanes, 3 mm timely versus actual stock abort 40→39/35, fallback 40/40. Compare this separately from supplemental placement warning: old-stock alarm cases have no gap1/bilateral candidate prior to abort but do have their own real stock alarm. This isolates missing carry reference from timing scarcity; historical combined cohort also loses 2 or 8 of the 33 failed references under early or late loss, respectively. No blanket 100% coverage assertion.

**Decision:** descriptive closure direction/time is promising, but both same-packet failure cases and earlier successful releases remain. No control update. For next work, examine causal pre-impact contact/load/closure chronology on newly frozen cases and whether existing sensors can distinguish transient legitimate closure; don't tune levels against these holdout examples. Separately investigate the 60 mm perception proposal boundary, without widening or bypassing the grasp/IK gate on these rejects.

## Reproduction

Linux CPU EGL, MuJoCo 4.1.0, NumPy 2.5.5, repository root:

```bash
python -m robot_grasp.so101.placement_closure_chronology --split dev --read experiments/placement_closure_chronology/dev --out /tmp/a35-dev
python -m robot_grasp.so101.placement_closure_chronology --split holdout --read experiments/placement_closure_chronology/holdout --out /tmp/a35-holdout
python -m unittest tests.test_placement_closure_chronology -v
sha256sum -c experiments/placement_closure_chronology/frozen.sha256
```

Omit `--read` and specify fresh output to simulate. To reproduce historical parity, extract the immutable linked alpha.34 experiment dev/holdout directories, run `--split history --read /path/to/carry_reference_audit`. Numbered xz files contain raw trajectories; `cases.json.xz` stores delivered prefix, references, observed qualifying/previous packets, timings and categories; summaries [dev](dev/summary.json), [holdout](holdout/summary.json), [history](history/summary.json).

Validation: [final full regression](logs/final.log) 616/617 passing, all four new tests passed; same known numerical `tests.test_mug_thread.ThreadingTests.test_saved_policy_and_pairs` discrepancy (max absolute difference .00401751) as the [prior pristine identical main test](https://github.com/lhh010/robot-grasp-sim/blob/cdf729d9af864e2d66cbc797218e199f3e1a05a1/experiments/lift_relative_aperture/logs/base.log), not a green-suite claim. [Focused](logs/focused.log), [replay](logs/replay.log) byte-identical all three cohorts including derived cases, frozen hashes checked. [Preflight](logs/payload-preflight.log) and [payload audit](logs/payload-audit.log) decoded the generated simulation archives, enumerated digest and string labels, and checked for credential/private-key/email patterns; raw simulated data only.
