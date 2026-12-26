# v0.87 protocol — same-duration lift + fixed post-loss exit

Parent cd3381ab43dc144a2fafe7796608f13c4a7a2788; lift progress exactly the
optional v0.86 hunk (03b4f5a08f88b817413926234d100e5334ae9d7d), no old archive
copied. Frozen cubic vs quintic on the same plan, H12/D7/.46N, 64 mm opening,
1.15 s lift and 1.50 s carry. No retuning from results. v0.83's actual
stop/open and unchanged horizon, nominal 40 ms phase 0 and stress 80 ms
phase 5 with two consecutive dropped ordinals per 12. No ground truth
used for the detector or control; perfect simulation sensors apart from
transport, no hardware. All lanes independently execute.
Six paired lanes: cubic nominal shadow/both; quintic nominal shadow/both;
quintic stress shadow/both. Test fixed 4 selected new dimensions × 4 new
pose seeds (5981000–03), then 5 disjoint chosen dimensions × 12 new pose
seeds (5980100–11); same sampled XY/yaw per seed across geometries, fixed
50g/friction. Dims exactly as code. No selection or test-set optimization.
First reproduce the pinned v0.86 historical seed 5970108 using its stored
observation, compare common result/compact trace and actual nominal
trigger step 3201 (quintic); compare intervention prefix and actual exit.
This is historical parity, not independent validation. Pre-lift actual
state and non-lift path hashes must match within profile and across profiles
(unless preflight rejects); equal initial hashes, fixed horizon, exact
shadow/intervention prefix and packet delivery through alarm; no alarm
means identical records except external mode key. Stress and nominal shadow
physical result and trace equal. Stop if integrity fails, investigate without
retuning. Archive per-scene records, all packets, summarize strict,
lift, collisions/mutual, release, >2N diagnostic, false abort, nominal and
stress alarm relative to old loss/support/mutual. Strict success excludes
aborted trials even if placement occurs; post-loss intervention cannot count
as recovery. Consider candidate only when no new harms or strict losses vs
its own shadow; combined comparison to original also required. Both dev
and holdout diagnostic regardless of gate; no default change. No model fit
or inference action selection; next step based on paired diversity only.

Commands from root: python -m robot_grasp.so101.novel_lift_exit --split dev
--out experiments/so101_novel_lift_exit/dev (one line); holdout analogous.
For parallel execution use --indices 0 (one geometry per process).
Recompute with --read <split-dir> --out <new-dir> --split <split>.
Historical: --historical <pinned archive .json.gz> --out <directory> .
