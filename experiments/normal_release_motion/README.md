# R5 · v1.0-alpha.25 candidate: normal release delay and object motion

[Protocol](PROTOCOL.md) · [Frozen dev/source hashes](FROZEN.json) · [Dev](dev/summary.json) · [Holdout and all 22 matched cases](holdout/summary.json)

## Result

Fresh Linux simulation from main 4bf03e6 (alpha.24), with original guarded-withdrawal control and release scoring. 96 development contexts, 720 independent holdout contexts, 856 new physical runs (98 + 758), plus six separate historical smoke runs. Holdout had six clean frame-0 rejects (kept in the 720 denominator; no physical run), 714 admitted originals, 237 strict successes, 20 collisions, 62 high-load (>2 N on either finger), 29 original release failures, 214 carry/place aborts, 188 safe abort exits. Exactly 22 no-carry/place-alarm original release failures qualified for diagnostic replay. All 22 were paired; no post-treatment selection; no early lift-stop cases in this subgroup. 10 box / 12 cylinder, one 135 g case and 21 at 145 g.

| Conditional subgroup | Stock retreat | Same-duration held release target |
|---|---:|---:|
| Sustained separation after original cutoff (22 cases) | 22 | 0 |
| No prior collision stratum (19) | 19 | 0 |
| Prior collision stratum (3) | 3 | 0 |
| Original release successes | 0 | 0 |
| Sustained time after cutoff | 202–338 ms; median 283 ms | none |
| Retreat bad-contact cases | 0 | 0 |
| Max object XY displacement while force-bearing contact, median | 10.39 mm | 3.92 mm |
| Max object upward displacement while force-bearing contact, median | 4.82 mm | 0 mm |
| Max object rotation while force-bearing contact, median | 19.92° | 6.55° |
| Whole retreat max XY >2 mm or rise >2 mm | 22 | 13 |
| Whole retreat max rotation >5° | 22 | 12 |
| Desk support <=0.1 N in at least one solve | 2 | 1 |

**Late separation is not a successful or safe placement.** During the same-solve force-bearing contact interval, all 22 stock cases displaced the object horizontally by >6.6 mm (minimum 6.6057 mm; maximum 17.97 mm), including all 19 without prior collision. Through sustained separation, median maximum rotation was 20.13°; two cylinders then had transient desk-support losses after separation and maximum rotations of 87.81° and 88.61°, with full-retreat XY movements of 44.21 mm and 49.43 mm. In the stock lanes each object was still supported (desk >0.1 N) through sustained separation; this did not prevent dragging or later disturbance. The two late support disturbances were at 422/432/442 ms (cylinder 43×44, seed 8350111, sustained separation 250 ms), and 500/502/522 ms (cylinder 47×49, seed 8350106, sustained separation 266 ms). The held-target 36×35 mm box at 135 g, seed 8350102 had nine unsupported solves at 264–280 ms and never sustained separation.

The hold lane repeats a commanded joint target, not a physically fixed arm: actual TCP maximum movement median 4.65 mm, maximum 25.43 mm, and its realized opening can differ from stock. Equal time and jaw law therefore support an effect of the **commanded retreat trajectory**, not a claim that the object can be safely freed by any movement, that the held tool is stationary, or that the jaw aperture is controlled independently. The old release threshold remains unchanged: all 44 diagnostic trajectories were scored unreleased at the original cutoff, and their eventual gap is not credited as success. No controller change or default switch.

The dev case (54×53 mm cylinder, seed 8351001, 145 g) similarly separated at +268 ms with stock and not with hold, but moved 3.87 mm horizontally and up 2.01 mm before separation; no policy was selected. Historical smoke: first two known alpha.24 no-alarm rows, 35×32 mm boxes, 135 g, seeds 6340100 and 6340103; stock 188 ms sustained, hold none, reproducing archive timings, separately from all new data. Their physically observed cutoff/trajectory parity is verified within the Linux replay, not asserted bit-exact across Windows. No pooling.

## Verification and reproduction

Each pair has exact original stock replay of all outcome fields, exact common prefix hash and state plus last release sample. Original reference and hold have identical pre-retreat state, both 460 retreat steps. The observer only reads cached MuJoCo solve kinematics and contacts and uses isolated scratch kinematics for integrated state (no extra live forward). All 23 fresh pairs have coherent time and next-state geometry checks, separately from original score definition (post-integrated gap >1 mm plus cached normal sum <0.01 N). For coherent solve lag, subtract 2 ms from the index convention, because the score cutoff is the last release *integrated* state. For movement, use the integrated cutoff pose as origin; same-solve contact statistics use force-bearing steps after cutoff with total normal >=.01 N. Full horizon and through-separation values use integrated poses; support is from the preceding solve. Counts of >2 mm / >5° are diagnostic thresholds, not policy acceptance criteria.

Python 3.12.16, MuJoCo 4.1.0, NumPy 2.5.5, Linux headless EGL, OPENBLAS_NUM_THREADS=1. No real robot. Targeted tests 4/4 passed (including every archive and coherent adjacent-state check); pristine parent full suite 575/576, final 579/580, same sole pre-existing `test_saved_policy_and_pairs` numerical mismatch (maximum absolute difference 0.00401751), no new failure. Holdout summary recomputed bit-identically from shards, frozen hashes verified. Full [logs](logs/) retained. Reproduce from root into a separate directory, e.g.:

```sh
python -m robot_grasp.so101.normal_release_motion --split dev --out /tmp/replay-dev --workers 4
python -m robot_grasp.so101.normal_release_motion --split holdout --out /tmp/replay-hold --workers 4
python -m robot_grasp.so101.normal_release_motion --split holdout --read experiments/normal_release_motion/holdout --out /tmp/recompute-hold
python -m unittest tests.test_normal_release_motion -v
python -m unittest -v
```

For the historical smoke only, call `simulate(tuple(x["args"]))` on the first two rows of `experiments/relief_replication/hold.json` and verify each with `verify`; those rows are archived in `historical_smoke.json.xz`. All cohort archives use atomic two-seed shards with clean rejects explicit. The shards include every original baseline; the summary includes all paired details.

## Next question

Ordinary retreat can break contact while shifting or tipping the object. Simply prolonging the open command at the placement target is also inadequate. Next isolate the onset of vertical preload and jaw slider opposition *before* the original release cutoff in non-alarm placement, versus successful releases matched by shape and mass; retain the original score and support evidence. Only after that look for a modest, causal change to placement/unloading with no new drag or contact-risk regression, independent fresh holdout. Do not switch to a longer wait or count delayed separation as success.
