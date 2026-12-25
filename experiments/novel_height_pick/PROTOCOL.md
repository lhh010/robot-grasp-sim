# v0.78 R5 tool-dependent pickup height and physical pick-and-place (frozen)

Base e7f1a4a; exact dependencies from v077 (f3db3a1, preflight and v076 depth)
and v075 (fd5c72b, support scorer). Historical v0.20 unchanged, no hardware.
One contrast: observed top/2 vs max(top/2, arm-specific floor). Fixed 12mm Panda
(9.25mm approx full-finger extension in v077 plus conservative >2mm margin),
13mm SO-101 (11mm distal box extension +2mm). Geometry-based before data.
Check ideal pad vertical envelope overlap with [desk, measured top] >=5mm each.
Same frozen first width-passing oriented proposal, no retries or post-truth
selection. Both policies use original 64mm approach/release/retreat target,
same stock rule grip .435N, stock joint plan and time, no adaptive changes.

Dev 5901000–03, identities 45x28x18,48x33x22,58x39x34,70x66x38 mm.
Holdout 5900100–11, identities 50x34x18,49x36x22,55x41x38,45x32x58,74x65x42.
Identity split before pose, 12 seed blocks x5. Shared no-arm calibrated depth
from physically settled object: centered compiled 50g rigid box, pose XY/yaw
as v076, +2mm support clearance, 800 2ms gravity steps. Desk friction .85,
object friction 1.6/.01/.001 condim4, elliptic cone impratio5. Copy same settled
qpos/qvel as setup to full robot scene, actual depth from settled no-arm scene,
not robot occlusion; never policy truth. No attachment/teleport after starting
robot trial. Each arm starts at original home, 64mm gap, same initial object.
Store raw depth hash and prediction, initial pose and state hash.

Re-plan complete original Trial.plan, gate approach/lower at 64mm actual
scratch qpos (v077 had candidate opening, not interchangeable); sample 20ms incl
endpoints, contact-mask robot vs desk and initially stationary object.
For all later paths check robot vs desk at both 0 and64mm qpos, not object at
original position; not proof of continuous or carried-object clearance.
Check pad overlap and no negative distances for inspected pairs. Reject
width, overlap, IK or negative preflight without motion; keep denominator.
No self-collision proof; actual solver-active undesired contacts tracked in
physical trial. Simulate all stages on admitted lanes, no control change
other than pickup height (and original plan-relative place height). Each
step record actual contact loads, arm state and actual gap. Strict actual pick:
10 consecutive 2ms samples of bilateral finger loads >.01N, desk load<.01N,
and relative rise >=80mm from settled origin during lift/carry.
Release requires observed separation >1mm to all active finger collision
geoms at release end, total jaw load <.01N, and command-release occurred
(no absolute 60mm dependency). Record legacy >60mm release flag for diagnosis.
Final 50 retreat samples v075 support-relative placement predicate, +Z face
up, goal, settling and unloaded jaws; strict = actual pick, release, supported
placement, no force-bearing undesired collision. Object–desk allowed, finger–
object allowed from close onward; loaded other pairs distinct welded bodies
or premature finger–object (> .01N) collision. Rigid box no modeled damage;
report forces, drop/miss, collision separately. Legacy score not used.
Test equal relative short/tall lifts and release at45mm observed separation
vs still-held. Integrity dev: paired identical initial state/plan candidate,
nontrigger lanes identical digest/score, physically settled initial object,
no intervention outside height. If preflight/score integrity fails stop before
holdout, not tune by outcomes. All assigned denominator incl refuses;
execution-only counts separate. No default switch or novel-class/generalization claim.
