"""Paired two-bay target selection on static MuJoCo RGB-D frames."""
import argparse
import hashlib
import json
import lzma
import time
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import active_occlusion as vision

ROOT = Path("experiments/target_order")
LAYOUTS = ("clear-clear", "bridge-clear", "seam-clear", "screen-bridge",
           "seam-screen", "bridge-seam", "blank-blank")
ITEMS = {"dev": [(32,38,35), (38,34,42)],
         "holdout": [(30,34,34), (34,38,37), (36,32,39), (38,40,41), (40,36,44)]}
SEEDS = {"dev": range(9981000,9981004), "holdout": range(9982000,9982012)}
BAYS = (-.065, .065)
MODES = ("fixed", "rank", "fixed_retry", "rank_retry")
N = vision.PIXELS


def jobs(split):
    return [(seed, *dims, layout) for seed in SEEDS[split] for dims in ITEMS[split]
            for layout in LAYOUTS]


def camera(view):
    pos = np.array([0., -.23, .285]) if view == "front" else np.array([0., 0., .36])
    z = pos - [0., 0., .035]
    z /= np.linalg.norm(z)
    x = np.array([1., 0., 0.])
    return pos, np.column_stack([x, np.cross(z, x), z])


def scene(job):
    seed, w, length, h, layout = job
    rng = np.random.default_rng([seed, w, length, h])
    half = np.array([w, length, h]) / 2000
    xml, truth, obstacles = [], [], []

    def box(center, radius, color=".35 .35 .35", obstacle=False):
        center, radius = np.array(center), np.array(radius)
        if obstacle:
            obstacles.append([(center-radius).tolist(), (center+radius).tolist()])
        xml.append(f'<geom type="box" pos="{" ".join(map(str,center))}" '
                   f'size="{" ".join(map(str,radius))}" rgba="{color} 1"/>')

    kinds = layout.split("-")
    if seed % 2:
        kinds.reverse()
    for bay, kind in zip(BAYS, kinds, strict=True):
        for sign in (-1, 1):
            box([bay + sign*.0325, 0, -.005], [.032, .08, .005])
        x, y = rng.uniform(-.002, .002, 2)
        x += bay if kind == "seam" else bay + rng.choice([-1, 1])*.032
        base = .018 if kind == "bridge" else 0.
        if base:
            box([x, y+.006, base/2], [.024, .028, base/2], obstacle=True)
        if kind == "screen":
            box([x, y-.043, .061], [.032, .005, .061], obstacle=True)
        top = base + h/1000
        box([x, y, base + half[2]], half, ".08 .80 .12", True)
        if kind != "blank":
            box([x, y, top+.0005], [.006, .006, .0005], ".90 .04 .04")
        distance = abs(x-bay)
        truth.append(dict(center=[x, y], top=top, half=half[:2].tolist(),
                          eligible=bool(kind != "blank" and not base and
                                        min(distance, .065-distance) >= half[0]+.0005)))
    for view in ("front", "top"):
        pos, rot = camera(view)
        quat = np.empty(4)
        mj.mju_mat2Quat(quat, rot.ravel())
        xml.append(f'<camera name="{view}" pos="{" ".join(map(str,pos))}" '
                   f'quat="{" ".join(map(str,quat))}" fovy="{vision.FOV}"/>')
    model = mj.MjModel.from_xml_string('<mujoco><worldbody><light pos="0 0 .6" '
        'ambient=".35 .35 .35"/>' + "".join(xml) + '</worldbody></mujoco>')
    return model, dict(items=truth, obstacles=obstacles)


def capture(job):
    model, truth = scene(job)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    frames = {}
    with mj.Renderer(model, height=N, width=N) as renderer:
        for view in ("front", "top"):
            renderer.update_scene(data, camera=view)
            rgb = vision.encode(renderer.render())
            renderer.enable_depth_rendering()
            depth = renderer.render()
            frames[view] = [rgb, vision.encode(np.where((depth>0) & (depth<6.55),
                                                        np.rint(depth*10000), 0).astype("<u2"))]
            renderer.disable_depth_rendering()
    return dict(job=list(job), truth=truth, frames=frames)

def observe(frame, view):
    rgb = vision.decode(frame[0], "u1", (N,N,3)).astype(float)
    depth = vision.decode(frame[1], "<u2", (N,N)).astype(float)/10000
    pos, rot = camera(view)
    coords = (np.arange(N)-vision.PRINCIPAL)/vision.FOCAL
    u, v = np.meshgrid(coords, -coords)
    world = np.stack([u*depth,v*depth,-depth], axis=-1) @ rot.T + pos
    r,g,b = rgb.transpose(2,0,1)
    red = (r>65) & (r>1.55*g) & (r>1.55*b) & (depth>0)
    green = (g>65) & (g>1.45*r) & (g>1.45*b) & (depth>0)
    return dict(depth=depth, pos=pos, rot=rot, world=world, red=red, green=green)


def fit(obs, bay):
    xyz = obs["world"]
    pts = xyz[obs["red"] & (abs(xyz[:,:,0]-bay)<.052)]
    if len(pts)<6 or np.ptp(pts[:,:2], axis=0).max()>.018:
        return None
    marker = np.median(pts, axis=0)
    center, top = marker[:2], marker[2]-.001
    if not .030<top<.065:
        return None
    local = xyz[:,:,:2]-center
    mask = obs["green"] & (abs(xyz[:,:,2]-top)<.0025) & (np.linalg.norm(local,axis=2)<.032)
    offsets = local[mask]
    if len(offsets)<45:
        return None
    lo, hi = offsets.min(0), offsets.max(0)
    if np.any(lo>-.010) or np.any(hi<.010) or np.max(abs(lo+hi))>.004:
        return None
    half = np.maximum(-lo,hi)+.002
    distance = abs(center[0]-bay)
    margin = min(distance-.0005, .0645-distance)-half[0]
    for axis in map(int, np.argsort(half, kind="stable")):
        points = vision.probes(vision.volumes(center,top,half,axis))
        if 2*half[axis]+.004<=vision.MAX_OPEN and vision.free_witness(points,[obs])[0]:
            return dict(center=center.tolist(), top=float(top), half=half.tolist(),
                        axis=axis, margin=float(margin))
    return None


def select(frames, mode):
    if mode not in MODES:
        raise ValueError(mode)
    views = ["front","top"] if mode.endswith("retry") else ["front"]
    attempts = []
    for view in views:
        obs = observe(frames[view], view)
        fits = [fit(obs, bay) for bay in BAYS]
        attempts.append(fits)
        options = [i for i,c in enumerate(fits) if c is not None]
        if mode.startswith("rank"):
            options = [i for i in options if fits[i]["margin"]>=.003 and fits[i]["top"]<=.046]
            options.sort(key=lambda i: -fits[i]["margin"])
        if options:
            return dict(index=options[0], attempts=attempts)
    return dict(index=None, attempts=attempts)


def score(decision, truth):
    i = decision["index"]
    if i is None:
        return "reject"
    c = decision["attempts"][-1][i]
    item = truth["items"][i]
    if not item["eligible"]:
        return "support_or_identity"
    if np.linalg.norm(np.array(c["center"])-item["center"])>.003 or abs(c["top"]-item["top"])>.003:
        return "pose"
    axis = c["axis"]
    if c["half"][axis]<item["half"][axis] or 2*c["half"][axis]+.004>vision.MAX_OPEN:
        return "width"
    for box in vision.volumes(c["center"], c["top"], c["half"], axis):
        if any(vision.overlaps(box, ob) for ob in truth["obstacles"]):
            return "obstacle"
    return "correct"


def evaluate(row, timing):
    result = dict(job=row["job"], available=any(i["eligible"] for i in row["truth"]["items"]))
    for mode in MODES:
        start = time.perf_counter_ns()
        d = select(row["frames"], mode)
        timing[mode].append(time.perf_counter_ns()-start)
        result[mode] = dict(**d, outcome=score(d, row["truth"]))
    return result

def summary(cases):
    out = dict(n=len(cases), available=sum(c["available"] for c in cases))
    for mode in MODES:
        pairs = [(c[mode]["outcome"]=="correct", c["rank_retry"]["outcome"]=="correct") for c in cases]
        right = sum(x for x,y in pairs)
        reject = sum(c[mode]["outcome"]=="reject" for c in cases)
        out[mode] = dict(correct=right, wrong=len(cases)-right-reject, reject=reject,
                         retry=sum(len(c[mode]["attempts"])>1 for c in cases),
                         rescue=sum(y and not x for x,y in pairs),
                         regress=sum(x and not y for x,y in pairs))
    return out


def analyze(rows, split):
    if [tuple(r["job"]) for r in rows]!=jobs(split):
        raise ValueError("unexpected cohort")
    timing = {mode:[] for mode in MODES}
    cases = [evaluate(r,timing) for r in rows]
    groups = {k:summary([c for c in cases if c["job"][-1]==k]) for k in LAYOUTS}
    blocks = {str(s):summary([c for c in cases if c["job"][0]==s]) for s in SEEDS[split]}
    z = summary(cases)
    win = z["rank_retry"]
    passed = (win["wrong"]==0 and win["correct"]>=.7*z["available"]
              and win["correct"]>max(z["fixed_retry"]["correct"],z["rank"]["correct"]))
    return dict(cases=cases, groups=groups, blocks=blocks, total=z, passed=passed), timing


def write(path, data):
    with path.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, separators=(",",":"))
        stream.write("\n")


def manifest(root):
    files = [Path(__file__),Path(vision.__file__),root/"PROTOCOL.md",
             *sorted((root/"dev").glob("*.xz")),root/"dev/summary.json"]
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def guard(root):
    if not json.loads((root/"dev/summary.json").read_bytes())["passed"]:
        raise ValueError("development gate failed")
    if manifest(root)!=json.loads((root/"frozen.json").read_bytes()):
        raise ValueError("frozen inputs changed")


def run(root, split, collect):
    if split=="holdout":
        guard(root)
    folder = root/split
    if collect:
        folder.mkdir()
        for i,job in enumerate(jobs(split)):
            with lzma.open(folder/f"{i:03}.xz", "xb", preset=1) as f:
                f.write(json.dumps(capture(job), allow_nan=False).encode())
    rows = [json.loads(lzma.decompress(p.read_bytes())) for p in sorted(folder.glob("*.xz"))]
    result, timing = analyze(rows,split)
    path = folder/"summary.json"
    if collect:
        write(path,result)
        write(folder/"timing_ns.json",timing)
        if split=="dev" and result["passed"]:
            write(root/"frozen.json",manifest(root))
    elif result!=json.loads(path.read_bytes()):
        raise ValueError("replay mismatch")
    print(split, result["total"], result["passed"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["collect","verify"])
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--split",choices=SEEDS,default="dev")
    args = parser.parse_args()
    run(args.root,args.split,args.action=="collect")
