# v0.76 R5 stationary category-free depth candidates (frozen)

Base e7f1a4a. Goal: test calibrated depth-only location, top height, closing span and
width feasibility before motion or learning. No category classifier, selected
grasp contact, IK, collision check, real hardware or novel pick success. The
known v0.20 benchmark remains unchanged.

Identity catalogue frozen before pose: development (40mm cube, 32x50x40 box,
57x72x45 box, 72x82x45 box) and holdout (32x48x62, 45x56x34, 43x43x40,
61x70x43, 76x84x45 boxes; 48mm diameter x55mm cylinder). No identity overlap;
the cylinder family is not seen in development; no learning performed. Seed
5881000–03 (dev) and 5880100–11 (holdout). Every identity receives all seeds,
shared XY jitter ±10mm, yaw ±30deg, no color/segmentation inputs. One empty
control per seed, each object paired clean and 32x32 center hole (raw NaN, no
filling). Fixtures are compiled actual MuJoCo primitive geometry, upright
with bottom at table, stationary render only (no settling or dynamics claims).

Camera at (.39,-.12,.26), vertical -Z, 320 square pixels, 36deg y-FOV, table
plane z=0. Axial depth backproject pixel centers. Raw depth and calibration
only, reject any invalid pixel in central 280x280 ROI (intentionally conservative),
foreground z>5mm (z<100mm), min 150 points, refuse foreground touching within
2 pixels of ROI border. No category or identity in proposal function.
Center from XY bounding extrema, top median surface; midpoint z=top/2 is
a geometric guess, not a validated grasp height. XY PCA ratio >=1.20 selects
major axis (finger-long convention), otherwise two fixed orthogonal yaw
hypotheses (0 and 90 deg, heading unresolved, not an identity prediction).
Primary yaw axial [-90,90) and its orthogonal. Baseline fixed world yaw 0/90
uses same points, width formula and budget. Each candidate closing axis
perpendicular to yaw, raw span max-min projection, add 2 pixel footprints
at measured top + 4mm opening allowance, width gate requested <=64mm; no
clipping and no full-route acceptance. Truth projected support function
box|axis⋅local X|*length+|axis⋅local Y|*width; cylinder diameter;
reference gate true geometric span + 4mm <=64mm. Compare per-candidate
width error, false acceptance/rejection and at-least-one feasible proposal,
not optimizing evaluated truth. For rectangular anisotropic boxes (aspect >=1.2)
compare principal heading axial error; symmetric/near-square/cylinder
orientation not uniquely attributed. All cases remain denominator; 12
independent seed blocks, not independent identities per frame. Untuned dev
integrity checks (full coverage, unchanged render state, correct raw-hole
and empty abstentions, exact archive replay). Candidate quality negative
results allowed. If gate passes, run full held-out identities without tuning.
Preserve exact float32 depth archive plus manifests and JSON records;
offline replay from raw data with fixed settings; report per identity and
per candidate. No train, no default, no execution authorization.
