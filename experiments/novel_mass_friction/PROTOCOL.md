# v0.89 frozen paired mass/friction and clamping effort

Start from main 272651ee9df5b0f30738be9228e79394279ddf6b (maintainer v0.88).
Replicate archived v0.88 summaries exactly before new work. Keep v0.88
two-arm controller and planning, cubic timing, H=max(depth half-height,13mm),
D+7mm, 64mm opening, 180-step ramp, no abort, no defaults. Compare 0.46
and 0.60 N. New chosen geometries and new seeds only: dev (55,23,17),
(53,27,20),(60,31,22),(65,37,25), 6001000–03; holdout (56,24,19),
(52,26,21),(59,30,20),(64,33,24),(69,38,27), 6000100–11.
Same nominal observed pose/depth candidate and exact reset state/plan
within arm, across all physics and grips. No oracle input. Cross 50/100g
and object sliding coefficient 1.6/1.0 (rest of friction vector unchanged).
Mass and inertia scale together, mj_setConst; no changes to other mass,
pad or table parameters. With stock equal geom priorities and MuJoCo
max mixing the effective sliding coefficient for desk and finger object
contacts changes from 1.6 to 1.0; this is object-surface friction, not an
isolated gripper friction intervention. Inspect actual solver contact
friction vectors, not just configured coefficient. Same initial nominal
settled pose across domains, no per-domain postsettle re-render.
4 domain cells ×2 arms ×2 grips per initial scene. Every admitted lane is
an actual pick/transfer/release. New dev 16, holdout 60, 1216 possible
executions, no policy training. Preserve refusal denominator; full runtime
scores, two 100ms tactile windows from v0.88, path hashes and reset hashes;
record actual effective friction and active object contact counts separately
for desk/fingers/other. No hand or fixture truth used for planning or
selection. Compare per-arm/domain, all scenes/identities/seeds, actual
strict, lift, mutual/nonmutual collisions, release failure, high (>2 N)
proxy and peak force. Per-grip rescue/regression and hindsight union
vs best fixed (only diagnostic, no deployed oracle); if stronger grip
dominates, no adaptive learning claim. Freeze all cells before data,
holdout remains independent; no switching policy after inspecting it.
Run dev then holdout; if integrity fails diagnose, do not tune domains.
