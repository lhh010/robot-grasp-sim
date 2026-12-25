# v0.77 R5 cross-arm preflight, frozen

Base e7f1a4a; exact v0.76 perception dependency copied from pinned 7da847c (blob
31f928ccb1f81fac9f0b6a810a500c2ea0607619) only, no old experiment archive or ref revival.
Question: can two frozen category-free depth candidates map to the Panda and SO-101
simulated grippers and stock approach/lower joint paths? This is stationary
kinematics/geometry, not contact, motion execution, or new-object grasp success.

Development identities D: 44x30x20, 50x34x36, 62x42x48, 76x68x40 mm. Holdout H:
52x30x20, 47x35x28, 54x43x44, 46x33x60, 72x65x38 mm (local X,Y,Z).
All new versus v0.76 identity catalogue, split before pose. D 5891000–03,
H 5890100–11 (60 scenes, 12 independent seed blocks). v0.76 depth-only
stationary unobstructed camera, pose() and oriented two candidates, same width/axis
rules; camera scene lacks robot, no occlusion claim. The twin arm scene is separately
compiled with box mass .05kg exact same pose and bottom on table, no settling/time
stepping. No truth used to select/modify candidates; truth only evaluate.
Every candidate on both arms remains in denominator, including width rejection.
If no proposal produce two refused slots. No route ranking or selection.

Nominal width pass <=64mm. Only width-pass attempts use requested value as equal
signed slide qpos per jaw, no clip. For compiled pad box geoms compute actual
minimum projected inner gap along target closing axis at terminal; compare true
box span + 4mm separately (diagnostic, not control). Also log gap with stock64
at terminal using same q. Check grasp TCP orientation and residual (<=0.08mm
position and <=0.001rad solver tolerance; actual pose residual logged), jaw closing
axis alignment. Reuse stock bench.Trial.plan directly for first approach (home
joint-space cubic blend to hover=.159) and lower to depth top/2. Stop at lower end;
stock grip controller would command 64mm, this experiment prescribes the fixed
requested opening in scratch kinematics, never executes it. Keep failed IK stage,
error and assigned denominator. Inspect each actual joint trajectory at 20ms
(every 10 samples) incl first+last; record minimum signed mj_geomDistance capped
at .10m between moving-body collision-mask-compatible robot geom and desk or
object, with pair body/geom ID and sample index; separately pad-to-desk min.
No self-collision, carried path or actual contact claim. Desk/world-welded base
excluded; no ground/riser query. A sampled pass is all inspected distances >=0,
not continuous guarantee or execution authorization. Do not change candidate
based on these truth diagnostics.

Unscored compiled box-pad witness: at arbitrary valid nominal orientation, transform
compiled finger pads relative to hand at home to ideal downward TCP Z 10mm and
15mm (fixed 40mm jaw command, yaw0), using box projected min Z to horizontal desk
plane; not solved IK and not full-tool distance. Compare Panda central pad +1.6mm,
SO-101 distal -1.0mm at low pose; raised +5mm. Record pad ids/body and local Z maxima.
Integrity dev: expected identity/seed/arm/slot count, immutable state/no mj_step,
compiled geometry and frame convention verified, low/raised analytic regression.
Any geometry/IK failures are findings not gate failures. Freeze algorithm/thresholds
before H; no retune on H. Preserve raw depth hash, observation, actual candidate
and stage diagnostics, full assigned summary, replay summary. No default,
training, motion/hardware, or change to v0.20 benchmark.
