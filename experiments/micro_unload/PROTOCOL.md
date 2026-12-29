# alpha.21 — bounded upward preload relief, simulation only
Base main 8ddc54e8707e5b9d874348840912333df7e18ded integrates alpha.18–20.
Original alpha.15 phase alarm / withdrawal, no mixing prior timeout or IK variants.
Dev (41,43),(53,52) mm seeds6311000–6311003; holdout (40,38),(45,46),(49,50),
(55,57),(58,56) seeds6310100–6310111; box/native cylinder × six masses
90/135/145/155/175/210g mu1.0. 96 dev,720 independent holdout, retain all rejects.
Dev lanes original, +1mm and +2mm upward micro relief, fixed parameters.
Both use the same gate: carry/place abort; stock withdrawal evaluated first,
not yet attempted, no current motion, original settling (21 positions/40ms
<=.025 rad/s and instantaneous <=.25rad/s), elapsed>=200ms, 51 consecutive
pre-command samples with prior both jaw cmds >=1.999 and actual opening <60mm,
absolute width change <0.5mm over 100ms, two distinct fresh post-alarm
packets each max force>=.15N. Remaining >=500 steps (100 micro + 400 normal
reserve). No ground truth in gate. One opportunity, including rejection.
Plan from measured arm position FK on scratch at original yaw. Target only
+1 or +2mm vertical, 200ms quintic interpolation, velocity<=.5rad/s,
acceleration<=10rad/s^2, q and lead command >=.005rad margin. Scratch FK curve
and command check lateral<=.5mm, vertical between -.25mm and amplitude+1mm.
Original static preflight (symmetric current and64mm) unchanged, PLUS reject-only
actual two slider coordinates, same collision/2mm desk margin. No object truth
in preflight. Never proceed on reject. Micro motion is a separately labeled
experimental action, not ordinary withdrawal admission. While active no
withdrawal overlap; on exit set hold to measured joints on stop or final
target, original withdrawal may later apply exact original gates.
Stop on stale source >80 steps, latest detected force > initial max+.5N,
opening drops >1mm from trigger, or fresh low load and encoder>=60mm.
Original jaw command and complete scoring unchanged. No increase in force.
Evaluator only: same-solve alpha20 contact forces versus post-integration
pose; matched absolute 20ms sample windows [actual first upward >=.05mm-50,
start) and [start+25,start+75) (100ms each), compare change vs stock;
require downward jaw-on-object Z and opposing tangential slide force both
decrease, with table support >.1N throughout exact sampled physics steps,
object rise <=1mm from before window and change in orientation <=5deg.
Report missing windows, support loss, object height/tilt separately.
Full actual micro motion, causality packets, static denial, force changes,
strict/collision/high2N/release/safe-exit deltas, hold horizon preserved.
Choice on dev only: zero new collision/high/release failure/strict loss/
safe loss, no unsupported or excessive object movement in matched windows,
at least one supported actual relief and net safe gain or release gain.
Choose most safe gains, then release gains, then lower amplitude.
If no dev admission, do NOT run candidate on holdout; record negative dev
and replay separately fixed eight alpha20 alarm/unreleased cases as historical
mechanism stress, never tune/choose against these. If dev admits, freeze
selected action/source and compare baseline/candidate on fresh 720 holdout
and history separately. No default.
