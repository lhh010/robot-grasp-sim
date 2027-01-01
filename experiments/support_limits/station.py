"""Independent free-body bench at the limits of the original XY/yaw envelope."""
from multiprocessing import get_context

import mujoco as mj
import numpy as np

from experiments.box_support import bench
from robot_grasp.so101 import region_trials as trials, scale_region as base

vision = base.vision
SEEDS = {"dev": range(9501000, 9501004), "holdout": range(9500100, 9500112)}
OFFSETS = (0, 4)
STEPS = 800


def jobs(split):
    return [(split, *obj, seed, mass, offset) for seed in SEEDS[split]
            for obj in bench.OBJECTS[split] for mass in bench.MASSES for offset in OFFSETS]


def pose(seed):
    rng = np.random.default_rng(seed)
    return rng.choice([-1, 1], 3) * rng.uniform([8., 8., 25.], [10., 10., 30.])


def simulate(args):
    _, shape, w, h, seed, mass, offset = args
    # Set the inertial frame before compilation, so off-centre bodies are not
    # optimized as if their geometric and inertial frames were identical.
    ref = vision.scene(vision.Fixture("limit", shape, (w, w, h)))
    i = ref.geom_bodyid[ref.geom("shape").id]
    inertia = ref.body_inertia[i] * (mass / (1000 * ref.body_mass[i]))
    diagonal = " ".join(map(str, inertia))
    size = " ".join(str(v/2000) for v in ((w, w, h) if shape == "box" else (w, h)))
    camera = " ".join(map(str, vision.CAM))
    m = mj.MjModel.from_xml_string(f"""<mujoco>
        <visual><global offwidth="{vision.PIXELS}" offheight="{vision.PIXELS}"/></visual>
        <worldbody>
          <geom name="desk" type="box" pos=".39 -.12 -.035" size=".49 .43 .035"/>
          <camera name="overhead" pos="{camera}" fovy="{vision.FOV}"/>
          <body name="target"><freejoint/>
            <inertial pos="{offset/1000} 0 0" mass="{mass/1000}" diaginertia="{diagonal}"/>
            <geom type="{shape}" size="{size}"/>
          </body>
        </worldbody></mujoco>""")
    d = mj.MjData(m)
    body = m.body("target").id
    desk = m.geom("desk").id
    x, y, yaw = pose(seed)
    a = np.deg2rad(yaw) / 2
    d.qpos[:] = [vision.CAM[0]+x/1000, vision.CAM[1]+y/1000, h/2000+.002,
                 np.cos(a), 0., 0., np.sin(a)]
    mj.mj_step(m, d, nstep=STEPS)
    with mj.Renderer(m, height=vision.PIXELS, width=vision.PIXELS) as renderer:
        renderer.enable_depth_rendering()
        renderer.update_scene(d, camera="overhead")
        depth = trials.edge_independent.encode(renderer.render().astype("<f4"))
    contacts = []
    for _ in range(STEPS):
        mj.mj_step(m, d)
        contacts.append(base.sensor.desk_contacts(m, d, desk))
    shift = 1000 * (d.xmat[body].reshape(3, 3).T @ (d.xipos[body] - d.xpos[body]))
    return dict(args=args, pose=[x, y, yaw], depth=depth, contacts=contacts,
                com_mm=(1000 * d.xipos[body, :2]).tolist(), local_shift_mm=shift.tolist())


def capture(task):
    path, group = task
    trials.write_xz(path, [simulate(args) for args in group])


def collect(root, split, workers):
    folder = root / split
    folder.mkdir(exist_ok=False)
    tasks = jobs(split)
    size = len(OFFSETS) * len(bench.MASSES)
    groups = [(folder / f"{i:03}.xz", tasks[i:i+size]) for i in range(0, len(tasks), size)]
    with get_context("spawn").Pool(workers, maxtasksperchild=5) as pool:
        for i, _ in enumerate(pool.imap_unordered(capture, groups), 1):
            print(split, i * size, "of", len(tasks), flush=True)
