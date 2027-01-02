"""Static dual-plate scenes. Object labels and contact forces are for scoring only."""
import base64
import itertools
import json
import lzma
from multiprocessing import get_context
import zlib

import mujoco as mj
import numpy as np

from robot_grasp.so101 import isolated_selection as policy

LAYOUTS = ("clear", "stack", "seam", "left", "right", "unsafe", "blocked", "unmarked")
SEEDS = {"smoke": range(9989000, 9989001), "dev": range(9981000, 9981004),
         "holdout": range(9982000, 9982012)}
ITEMS = {"smoke": (("box", 38, 43),),
         "dev": (("box", 36, 42), ("cylinder", 40, 45)),
         "holdout": (("box", 32, 40), ("box", 39, 46), ("box", 46, 50),
                     ("cylinder", 35, 39), ("cylinder", 44, 48))}
COLORS = {"red": ".95 .04 .03", "blue": ".04 .12 .95"}


def jobs(split):
    return [(split, seed, *item, layout) for seed, item, layout in
            itertools.product(SEEDS[split], ITEMS[split], LAYOUTS)]


def objects(job):
    _, seed, shape, width, height, layout = job
    rng = np.random.default_rng([998, seed, width, height])
    # Swap tag priority and which lane is unsafe independently within each block.
    mirror = (seed // 2) % 2
    states = {"clear": ("clear", "clear"), "stack": ("stack", "clear"),
              "seam": ("seam", "clear"), "left": ("clear", "stack"),
              "right": ("stack", "clear"), "unsafe": ("seam", "stack"),
              "blocked": ("clear", "clear"), "unmarked": ("clear", "stack")}[layout]
    if mirror and layout not in ("left", "right"):
        states = states[::-1]
    # Mirror the offsets as well as the occluder in the paired side layouts.
    jitter = rng.uniform(-2, 2, (2, 2))
    if layout == "right":
        jitter = jitter[::-1] * [-1, 1]
    result = []
    for i, state in enumerate(states):
        tag = policy.TAGS[(seed+i) % 2]
        if layout == "unmarked" and state == "clear":
            tag = None
        x, y = jitter[i] + [120*i-60, 0 if state == "seam" else 46]
        mass = (135, 155)[(seed + seed//2 + i) % 2]
        result.append(dict(tag=tag, kind=state, mass_g=mass, xy_mm=[x, y]))
    return result


def camera_xml(view):
    position, axes = policy.camera(view)
    quat = np.empty(4)
    mj.mju_mat2Quat(quat, axes.ravel())
    return (f'<camera name="{view}" fovy="{policy.FOV}" '
            f'pos="{" ".join(map(str, position/1000))}" quat="{" ".join(map(str, quat))}"/>')


def model(job, items):
    _, _, shape, w, h, layout = job
    dimensions = [w, w, h] if shape == "box" else [w, h]
    size = " ".join(str(v/2000) for v in dimensions)
    geoms = []
    for i, obj in enumerate(items):
        x, y = np.array(obj["xy_mm"]) / 1000
        z = 0.
        if obj["kind"] == "stack":
            z = .014
            r = (w+12)/2000
            geoms.append(f'''<body name="pad{i}" pos="{x} {y} .0075"><freejoint/>
                <geom type="box" size="{r} {r} .007" mass=".065" rgba=".62 .57 .48 1"/>
                </body>''')
        tag = obj["tag"]
        marker = "" if not tag else f'''<geom type="box" size=".007 .007 .0005"
            pos="0 0 {h/2000+.0005}" mass="0" contype="0" conaffinity="0"
            rgba="{COLORS[tag]} 1"/>'''
        geoms.append(f'''<body name="item{i}" pos="{x} {y} {z+h/2000+.001}"><freejoint/>
            <geom type="{shape}" size="{size}" mass="{obj["mass_g"]/1000}" rgba=".04 .82 .10 1"/>
            {marker}</body>''')
    if layout in ("left", "right", "blocked"):
        x, half = {"left": (-.101, .083), "right": (.101, .083), "blocked": (0., .19)}[layout]
        geoms.append(f'<geom type="box" size="{half} .005 .09" pos="{x} -.029 .09"/>')
    n = policy.PIXELS
    return mj.MjModel.from_xml_string(f'''<mujoco>
      <visual><global offwidth="{n}" offheight="{n}"/><quality offsamples="0"/></visual>
      <worldbody>
        <light pos="0 0 .7" ambient=".35 .35 .35" diffuse=".65 .65 .65"/>
        <geom name="front" type="box" pos="0 -.061 -.006" size=".2 .059 .006"/>
        <geom name="back" type="box" pos="0 .061 -.006" size=".2 .059 .006"/>
        {"".join(camera_xml(view) for view in policy.VIEWS)}
        {"".join(geoms)}
      </worldbody></mujoco>''')


def reactions(m, d, targets, plates):
    """Vertical force on each body from front plate, back plate and other bodies."""
    values = np.zeros((2, 3))
    force = np.empty(6)
    for index, contact in enumerate(d.contact):
        if contact.efc_address < 0:
            continue
        a, b = contact.geom
        mj.mj_contactForce(m, d, index, force)
        grams = float(contact.frame.reshape(3, 3)[:, 2] @ force[:3]) * 1000 / -m.opt.gravity[2]
        for geom, other, load in ((a, b, -grams), (b, a, grams)):
            target = targets.get(m.geom_bodyid[geom])
            if target is not None:
                values[target, plates.get(other, 2)] += load
    return values.tolist()


def capture(job):
    items = objects(job)
    m = model(job, items)
    d = mj.MjData(m)
    targets = {m.body(f"item{i}").id: i for i in range(2)}
    plates = {m.geom(name).id: i for i, name in enumerate(("front", "back"))}
    mj.mj_step(m, d, nstep=600)
    trace = []
    for _ in range(100):
        mj.mj_step(m, d)
        speed = np.linalg.norm(d.qvel.reshape(-1, 6)[:, :3], axis=1).max() * 1000
        trace.append([reactions(m, d, targets, plates), float(speed)])
    for body, i in targets.items():
        items[i]["actual_mm"] = (1000*d.xpos[body]).tolist()
    frames = {}
    n = policy.PIXELS
    with mj.Renderer(m, height=n, width=n) as renderer:
        for view in policy.VIEWS:
            renderer.update_scene(d, camera=view)
            image = renderer.render().tobytes()
            renderer.enable_depth_rendering()
            depth = renderer.render()
            axial = np.where((depth > 0) & (depth < 6.5535), np.rint(depth*10000), 0).astype("<u2")
            renderer.disable_depth_rendering()
            frames[view] = base64.b64encode(zlib.compress(image+axial.tobytes(), 3)).decode("ascii")
    return dict(job=job, items=items, trace=trace, frames=frames)


def decode(encoded):
    data = zlib.decompress(base64.b64decode(encoded, validate=True))
    n = policy.PIXELS
    if len(data) != 5*n*n:
        raise ValueError("corrupt RGB-D frame")
    rgb = np.frombuffer(data, np.uint8, 3*n*n).reshape(n, n, 3)
    depth = np.frombuffer(data, "<u2", offset=3*n*n).reshape(n, n)
    return rgb, depth


def write_xz(path, records):
    raw = json.dumps(records, separators=(",", ":"), allow_nan=False).encode()
    path.write_bytes(lzma.compress(raw, preset=2))


def read_xz(path):
    return json.loads(lzma.decompress(path.read_bytes()))


def shard(task):
    path, group = task
    write_xz(path, [capture(job) for job in group])


def collect(root, split, workers):
    folder = root / split
    folder.mkdir(parents=True, exist_ok=False)
    cohort = jobs(split)
    width = len(LAYOUTS)
    tasks = [(folder / f"{i:03}.xz", cohort[i:i+width]) for i in range(0, len(cohort), width)]
    with get_context("spawn").Pool(workers, maxtasksperchild=4) as pool:
        for i, _ in enumerate(pool.imap_unordered(shard, tasks), 1):
            print(split, i * width, "of", len(cohort), flush=True)
