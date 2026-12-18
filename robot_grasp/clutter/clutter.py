"""Multi-object workcell, RGB-D instance extraction and planar grasp planning."""
from robot_grasp.paths import WEIGHTS_DIR
import itertools

import mujoco as mj
import numpy as np

from robot_grasp.core.elastic import add_faces
from robot_grasp.core.lab import START, quat
from robot_grasp.vision.rgbd import CAMERA, WIDTH, HEIGHT, SHAPES, Detection, NoDetection, geometry, infer
from robot_grasp.vision.vision_env import workcell, set_shape

MODEL = WEIGHTS_DIR / "clutter_rgbd.npz"
PREFIXES = ("", "b_", "c_")
SLOTS = np.array([[.38,.15],[.50,.15],[.62,.15]])


def scene():
    spec = workcell("cube")
    spec.worldbody.add_camera(name="bins", pos=[.50,.15,.39], fovy=56.)
    for prefix, shape in zip(PREFIXES[1:], SHAPES[1:]):
        body = spec.worldbody.add_body(name=prefix+"cube", pos=[.49,-.15,.021])
        body.add_freejoint(name=prefix+"cube_free")
        body.add_geom(name=prefix+"cube_geom", type=mj.mjtGeom.mjGEOM_BOX,
                      size=[.02,.011,.02], mass=.025, condim=4,
                      friction=[1.3,.01,.001], rgba=[.95,.69,.28,1])
        add_faces(body, prefix)
        set_shape(spec, shape, prefix)
    spec.site("Goal").pos[:] = [*SLOTS[0], .0006]
    for slot in SLOTS[1:]:
        spec.worldbody.add_site(type=mj.mjtGeom.mjGEOM_BOX, pos=[*slot,.0006],
            size=[.057,.057,.0005], rgba=[.18,.85,.48,.9])
    return spec


def free_slots(depth):
    """Exclude occupied/obstructed drop corridors using a second depth view."""
    focal = HEIGHT/(2*np.tan(np.radians(28)))
    v,u = np.nonzero((depth < .375) & (depth > .02))
    x = .50+(u-(WIDTH-1)/2)*depth[v,u]/focal
    y = .15-(v-(HEIGHT-1)/2)*depth[v,u]/focal
    return [j for j,(gx,gy) in enumerate(SLOTS)
            if not np.any((abs(x-gx)<.059) & (abs(y-gy)<.073))]


def axes(yaw):
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    return np.array([[c,s],[-s,c]])


def center(p):
    return np.array([p.x,p.y])


def half(p):
    return np.array([{"cube":.020,"ball":.021,"egg":.030,"bottle":.021,"mug":.040}.get(p.shape,.048), .020])


def separation(a, b, size=None, offset=0.):
    """Signed separating-axis clearance between oriented footprints."""
    u, v = axes(a.yaw), axes(b.yaw)
    directions = np.vstack([u,v])
    distance = abs(directions @ (center(b)-center(a)-offset*u[0]))
    ra = abs(directions @ u.T) @ (half(a) if size is None else size)
    rb = abs(directions @ v.T) @ half(b)
    return float(np.max(distance-ra-rb))


def layout(rng):
    # Reject interpenetration and silhouettes cut off by the overhead camera.
    for _ in range(300):
        poses = []
        for shape in rng.permutation(SHAPES):
            for _ in range(100):
                yaw = rng.uniform(-32,32)
                size = np.array([.02 if shape == "cube" else .048,.02])
                bounds = [.136,.112] - abs(axes(yaw).T) @ size
                p = Detection(str(shape), *(START+rng.uniform(-bounds,bounds)), .040, yaw)
                if all(separation(p, q) > .006 for q in poses):
                    poses.append(p)
                    break
        if len(poses) != 3:
            continue
        # Include a close pair, with a clear first move.
        if min(separation(a,b) for a,b in itertools.combinations(poses,2)) < .022 and candidates(poses, {}):
            return {p.shape:p for p in poses}
    raise RuntimeError("Layout sampling failed")


def reset_scene(env, poses):
    env.reset()
    for prefix, name in zip(PREFIXES, SHAPES):
        p = poses[name]
        env.d.joint(prefix+"cube_free").qpos[:] = [p.x, p.y, .020, *quat(p.yaw)]
    mj.mj_forward(env.m, env.d)


def candidates(poses, attempts, strategy="plan"):
    """Rank feasible finger sweeps. Only camera estimates and attempt memory enter."""
    options = []
    for i,p in enumerate(poses):
        n = attempts.get(p.shape, 0)
        if n >= 2 or abs(p.yaw)>48:
            continue
        others = [q for j,q in enumerate(poses) if i!=j]
        # Finger pads and knuckles sweep across the short axis on closing.
        if any(separation(p,q)<.002 for q in others):
            continue
        offsets = [0.,-.011,.011] if p.shape in ("bar","round") else [0.]
        for offset in offsets:
            gap = min([separation(p,q,[.016,.062],offset) for q in others]+[.08])
            if gap < .004:
                continue
            frees = sum(separation(q,p,[.016,.062])<.004 for q in others)
            score = 35*frees + min(gap*1000,45) - abs(offset)*1800 - 90*n
            if strategy == "nearest":
                score = -np.linalg.norm(center(p)-START)*1000-abs(offset)*1800-150*n
            options.append(dict(index=i, offset=offset, clearance_mm=round(gap*1000,2),
                                frees=int(frees), score=round(float(score),2)))
    return sorted(options, key=lambda c:-c["score"])


def components(depth):
    """Four-connected foreground components using row runs and union-find."""
    mask = (depth > CAMERA[2]-.055) & (depth < CAMERA[2]-.03)
    parent, spans, previous = [], [], []
    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for y, line in enumerate(mask):
        current = []
        for x1,x2 in np.flatnonzero(np.diff(np.r_[False,line,False])).reshape(-1,2):
            k = len(parent)
            parent.append(k)
            spans.append((y,x1,x2))
            current.append(k)
            for j in previous:
                _,a,b = spans[j]
                if x1<b and x2>a:
                    parent[root(j)] = root(k)
        previous = current
    groups = {}
    for i,span in enumerate(spans):
        groups.setdefault(root(i), []).append(span)
    for runs in groups.values():
        if sum(b-a for y,a,b in runs)<350:
            continue
        isolated = np.full_like(depth, np.nan)
        for y,a,b in runs:
            isolated[y,a:b] = depth[y,a:b]
        yield isolated


def observe(rgb, depth, weights):
    poses = []
    for part in components(depth):
        p = infer(rgb,part,weights)
        features = geometry(rgb,part)[0]
        # An unexpectedly large or merged component is unsafe to approach.
        if features[0]>.106 or features[1]>.064 or features[2]>.066:
            raise NoDetection("merged or oversized silhouette")
        poses.append(p)
    return poses
