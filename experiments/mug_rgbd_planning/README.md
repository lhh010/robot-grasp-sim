# v0.32: SO-101 depth estimate drives the actual mug-grasp plan

This is the first camera-to-planning bridge for the **known 1× simulated
mug**, not an unknown-object classifier or a grasp-part selector. The
arm starts at home, the cup is single and unobstructed, and the camera
and desk are calibrated. The scene is a fixed workspace with a restricted
mug yaw range; outside that range the estimator can abstain.

A top-down camera captures synchronized RGB and metric depth without
advancing physics. Only depth is used for pose: a metric height band
extracts the tabletop silhouette, a radius cutoff ignores the handle
when refining the center, and the silhouette's distal protrusion
yields a directed handle angle. This uses fixed known-mug dimensions.
**No segmentation pixels, true object position, or true yaw are used by
the depth estimator.** The actor, IK targets and continuous yaw residual
read the same explicit estimate. Intercepted-IK tests check that moving
this estimate changes planned targets, while changing hidden fixture
coordinates under a fixed estimate does not change the plan. A rejected
frame is not replaced with the actual pose.

The existing actor is frozen and still chooses grasp height and residual
heading for a centered body attempt. Planner and force parameters are
identical for both conditions. The comparator uses a noisy **fixture**
estimate, not an external vision system. Scoring uses true simulator
coordinates only after the attempt. The gripper firmware and physical arm
are not tested.

## Reproduce

From the repository root with existing model assets and actor weights.
Use an appropriate MuJoCo renderer; set `MUJOCO_GL=egl` on compatible
headless Linux. Run development (5140100–5140105) separately from fresh
holdout (5170100–5170111):

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
python -m robot_grasp.so101.mug_rgbd_planning development --out replay/mug_rgbd_planning
python -m robot_grasp.so101.mug_rgbd_planning holdout --out replay/mug_rgbd_planning --frames
python -m unittest tests.test_mug_rgbd_planning
```

The optional frames contain synchronized `rgb` and `depth_m`, indexed by
fixture seed for both attempts; numeric pose metadata and result rows are
archived here. The RGB pixel values do not enter the estimator.

## Results

| Source | Estimates/plans | Clean upright placements | Median XY error | Median absolute heading error |
| --- | ---: | ---: | ---: | ---: |
| Noisy simulator fixture | 12/12 | 11/12 | 3.64 mm | 5.01° |
| Camera depth | 12/12 | 12/12 | 1.21 mm | 1.97° |

No abstentions occurred on this holdout; both modes also finished all six
development cases. The two held-out outcomes differ only at seed 5170101,
which hit a collision under the noisy fixture input and finished upright under
depth input. The fixture-mode rows match all original score fields for the
same 12 seeds replayed on unmodified main in the same runtime. The single
discordant pair is not evidence of a general improvement in success.
