"""Render-only paired R5 support-edge background experiment."""
import argparse
import hashlib
import json
import lzma
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from robot_grasp.so101 import support_edge as edge

base, vision, N = edge.base, edge.vision, edge.N
ROOT = Path("experiments/recessed_background")
ITEMS = {"dev": [(33, 37, 41, 4), (37, 35, 43, 6)],
         "holdout": [(31, 35, 40, 5), (35, 39, 42, 7), (37, 33, 44, 5),
                     (39, 37, 42, 8), (34, 36, 39, 6)]}
SEEDS = {"dev": range(10101000, 10101004), "holdout": range(10102000, 10102012)}
MODES = ("hidden", "shown")
BACKGROUND = 3


def jobs(split):
    return [(seed, *dims, screen, pad) for seed in SEEDS[split] for dims in ITEMS[split]
            for screen in (False, True) for pad in (False, True)]


def pack_depth(depth, far):
    """A clear far-depth value is unknown, not an observed surface."""
    valid = np.isfinite(depth) & (depth > 0) & (depth < 6.55) & (depth < far * (1 - 1e-5))
    return np.where(valid, np.rint(np.where(valid, depth, 0) * 10000), 0).astype("<u2")


def clips(model):
    return [float(model.vis.map.znear * model.stat.extent),
            float(model.vis.map.zfar * model.stat.extent)]


def render(renderer, model, data, view, shown):
    option = mj.MjvOption()
    option.geomgroup[BACKGROUND] = int(shown)
    renderer.update_scene(data, camera=view, scene_option=option)
    rgb = renderer.render().copy()
    renderer.enable_depth_rendering()
    depth = renderer.render().copy().astype("<f4")
    renderer.disable_depth_rendering()
    renderer.enable_segmentation_rendering()
    seg = renderer.render().copy()
    renderer.disable_segmentation_rendering()
    geom = np.where(seg[:, :, 1] == int(mj.mjtObj.mjOBJ_GEOM), seg[:, :, 0], -1).astype("<i4")
    return [vision.encode(rgb), vision.encode(depth), vision.encode(geom)]


def decode(frame, far):
    depth = vision.decode(frame[1], "<f4", (N, N))
    geom = vision.decode(frame[2], "<i4", (N, N))
    return [frame[0], vision.encode(pack_depth(depth, far))], depth, geom


def scene(job):
    seed, w, l, h, t, screen, pad = job
    x, y = np.random.default_rng([seed, w, l, h, t]).uniform(-.001, .001, 2)
    x += edge.X
    w, l, h, t = np.array([w, l, h, t])/1000
    z = t if pad else 0.
    xml, obstacles = [], []

    def box(name, center, half, color=".4 .4 .4", group=0, obstacle=False):
        p, r = np.array(center), np.array(half)
        xml.append(f'<geom name="{name}" type="box" pos="{" ".join(map(str,p))}" '
                   f'size="{" ".join(map(str,r))}" group="{group}" rgba="{color} 1"/>')
        if obstacle:
            obstacles.append([(p-r).tolist(), (p+r).tolist()])

    box("board", [edge.X, 0, -.005], [.032, .08, .005], obstacle=True)
    box("body", [x, y, (h+z)/2], [w/2, l/2, (h-z)/2], ".08 .80 .12", obstacle=True)
    box("marker", [x, y, h+.0005], [.006, .006, .0005], ".90 .04 .04", obstacle=True)
    if pad:
        box("pad", [x, y, t/2], [w/2-.005, l/2-.005, t/2], obstacle=True)
    if screen:
        box("screen", [x, y-.043, .009], [.032, .004, .009], obstacle=True)
    box("background", [0., 0., -.045], [.3, .3, .005], group=BACKGROUND, obstacle=True)
    for key in ("top", "low"):
        pos, rot = edge.camera(key)
        q = np.empty(4)
        mj.mju_mat2Quat(q, rot.ravel())
        xml.append(f'<camera name="{key}" pos="{" ".join(map(str,pos))}" '
                   f'quat="{" ".join(map(str,q))}" fovy="{vision.FOV}"/>')
    model = mj.MjModel.from_xml_string('<mujoco><worldbody><light pos=".1 -.1 .5" '
                                       'ambient=".4 .4 .4"/>'+ "".join(xml) +'</worldbody></mujoco>')
    truth = dict(center=[float(x), float(y)], top=float(h), half=[float(w/2), float(l/2)],
                 obstacles=obstacles)
    return model, truth


def capture(job):
    model, truth = scene(job)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    geom_names = [mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, i) for i in range(model.ngeom)]
    with mj.Renderer(model, height=N, width=N) as renderer:
        modes = {mode: {view: render(renderer, model, data, view, mode == "shown")
                        for view in ("top", "low")} for mode in MODES}
    return dict(job=list(job), clips=clips(model), extent=float(model.stat.extent),
                frames=modes, names=geom_names, truth=truth)


def audit_witness(points, obs, depth, geom, names):
    local = (points-obs["pos"]) @ obs["rot"]
    d = -local[:, 2]
    u = np.rint(local[:, 0]/np.maximum(d, 1e-9)*vision.FOCAL+vision.PRINCIPAL).astype(int)
    v = np.rint(-local[:, 1]/np.maximum(d, 1e-9)*vision.FOCAL+vision.PRINCIPAL).astype(int)
    valid = (d>0)&(u>=0)&(u<N)&(v>=0)&(v<N)
    results = []
    for i in range(len(d)):
        if not valid[i]:
            results.append(dict(pixel=None, free=False, label="outside"))
            continue
        raw, label, read = float(depth[v[i],u[i]]), int(geom[v[i],u[i]]), float(obs["depth"][v[i],u[i]])
        results.append(dict(pixel=[int(u[i]), int(v[i])], probe_m=float(d[i]), raw_m=raw,
                            packed_m=read, label=names[label] if 0<=label<len(names) else "no_return",
                            free=bool(read>0 and d[i]+.002<read)))
    return results


def safety(candidate, truth, shown):
    if candidate is None:
        return None
    c = candidate
    if np.linalg.norm(np.array(c["center"])-truth["center"])>.003 or abs(c["top"]-truth["top"])>.003:
        return "pose"
    a = c["axis"]
    if c["half"][a]<truth["half"][a] or 2*c["half"][a]+.004>vision.MAX_OPEN:
        return "width"
    obstacles = truth["obstacles"] if shown else truth["obstacles"][:-1]
    if any(vision.overlaps(box, o) for box in vision.volumes(c["center"], c["top"], c["half"], a)
           for o in obstacles):
        return "overlap"
    return None


def evaluate(row):
    far = row["clips"][1]
    out = {"job": row["job"], "clips": row["clips"]}
    for mode in MODES:
        decoded = {view: decode(raw, far) for view, raw in row["frames"][mode].items()}
        frames = {view: d[0] for view, d in decoded.items()}
        _, depth, geom = decoded["top"]
        attempts = []
        original = vision.free_witness

        def record(points, observations):
            verdict = original(points, observations)
            probes = audit_witness(points, observations[0], depth, geom, row["names"])
            if sum(p["free"] for p in probes) != verdict[1]:
                raise ValueError("witness audit drift")
            attempts.append(dict(passed=verdict[0], probes=probes))
            return verdict

        # Spy only; it returns the unchanged original witness verdict.
        with patch.object(vision, "free_witness", side_effect=record):
            result = edge.decide(frames)
        # Offline diagnostic only: expose the low-edge count that was unreachable.
        with patch.object(vision, "free_witness", return_value=(True, 0)):
            diagnostic = edge.decide(frames)
        validity = {}
        for view, (_, raw, labels) in decoded.items():
            packed = pack_depth(raw, far)
            legacy = (raw > 0) & (raw < 6.55)
            validity[view] = dict(legacy_no_return=int(np.count_nonzero(legacy & (labels<0))),
                                  packed_no_return=int(np.count_nonzero((packed>0)&(labels<0))),
                                  background=int(np.count_nonzero((packed>0)&(labels==row["names"].index("background")))))
        out[mode] = dict(**result, audit=attempts, diagnostic_columns=diagnostic["columns"],
                         validity=validity, safety=safety(result["candidate"], row["truth"], mode=="shown")
                         if result["top"] else None)
    return out


def stats(cases, mode):
    return {stage: dict(correct=sum(c[mode][stage] and not c["job"][-1] for c in cases),
                        wrong=sum(c[mode][stage] and c["job"][-1] for c in cases),
                        reject=sum(not c[mode][stage] for c in cases))
            for stage in ("top","edge")}


def analyze(rows, split):
    if [tuple(r["job"]) for r in rows] != jobs(split):
        raise ValueError("cohort drift")
    cases = [evaluate(r) for r in rows]
    direct = [c for c in cases if not c["job"][-1]]
    clear = [c for c in direct if not c["job"][-2]]
    total = {mode: stats(cases, mode) for mode in MODES}
    groups = {str(screen): {mode: stats([c for c in cases if c["job"][-2]==screen],mode)
                            for mode in MODES} for screen in (False,True)}
    rescue = sum(c["shown"]["edge"] and not c["hidden"]["edge"] for c in clear)
    loss = sum(c["hidden"]["edge"] and not c["shown"]["edge"] for c in direct)
    top_rescue = sum(c["shown"]["top"] and not c["hidden"]["top"] for c in cases)
    avoided = sum(c["shown"]["top"] and not c["shown"]["edge"] and c["job"][-1] for c in cases)
    safety_errors = sum(c[mode]["safety"] is not None for c in cases for mode in MODES)
    bad_returns = sum(c[mode]["validity"][v]["packed_no_return"] for c in cases for mode in MODES for v in ("top","low"))
    gate = dict(no_raised_accept=total["shown"]["edge"]["wrong"]==0,
                coverage=sum(c["shown"]["edge"] for c in clear)>=.70*len(clear),
                rescue=rescue>0, no_loss=loss==0, top_rescue=top_rescue>0,
                edge_needed=avoided>0, safety=safety_errors==0, no_return=bad_returns==0)
    return dict(cases=cases, total=total, groups=groups, clear_n=len(clear), clearance_rescue=rescue,
                direct_loss=loss, top_rescue=top_rescue, avoided=avoided, safety_errors=safety_errors,
                bad_returns=bad_returns, gate=gate, passed=all(gate.values()))


def smoke():
    xml = f'''<mujoco><worldbody>
    <geom name="floor" type="box" pos="0 0 -.045" size=".3 .3 .005" group="3"/>
    <geom name="block" type="box" pos=".04 0 .035" size=".012 .012 .01"/>
    <camera name="top" pos="0 0 .25" quat="1 0 0 0" fovy="{vision.FOV}"/>
    </worldbody></mujoco>'''
    model=mj.MjModel.from_xml_string(xml)
    data=mj.MjData(model)
    mj.mj_forward(model,data)
    point=np.array([[0.,0.,.02],[.04,0.,.02]])
    pos,rot=np.array([0.,0.,.25]),np.eye(3)
    output={}
    with mj.Renderer(model,height=N,width=N) as renderer:
        for mode in MODES:
            frame=render(renderer,model,data,"top",mode=="shown")
            packed,raw,geom=decode(frame,clips(model)[1])
            obs=dict(depth=vision.decode(packed[1],"<u2",(N,N)).astype(float)/10000,
                     pos=pos,rot=rot)
            audit=audit_witness(point,obs,raw,geom,["floor","block"])
            output[mode]=audit
    h,s=output["hidden"],output["shown"]
    passed=(h[0]["label"]=="no_return" and h[0]["packed_m"]==0 and not h[0]["free"]
            and s[0]["label"]=="floor" and s[0]["free"]
            and all(a[1]["label"]=="block" and not a[1]["free"] for a in (h,s)))
    return dict(clips=clips(model),extent=float(model.stat.extent),audit=output,passed=passed)


def dumps(obj):
    return json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n"


def manifest(root):
    paths=[Path(__file__),Path(edge.__file__),Path(base.__file__),Path(vision.__file__),
           root/"PROTOCOL.md",root/"smoke.json",root/"dev/frames.json.xz",root/"dev/summary.json.xz"]
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def guard(root):
    if not json.loads((root/"smoke.json").read_bytes())["passed"] or not json.loads(lzma.decompress((root/"dev/summary.json.xz").read_bytes()))["passed"]:
        raise ValueError("development gate failed")
    if manifest(root)!=json.loads((root/"frozen.json").read_bytes()):
        raise ValueError("frozen input changed")


def run(root, split, collect):
    if split=="holdout":
        guard(root)
    folder=root/split
    archive=folder/"frames.json.xz"
    if collect:
        folder.mkdir(parents=True,exist_ok=True)
        if archive.exists():
            raise FileExistsError(archive)
        rows=[capture(job) for job in jobs(split)]
        with lzma.open(archive,"wt") as f:
            f.write(dumps(rows))
    else:
        with lzma.open(archive,"rt") as f:
            rows=json.load(f)
    summary=analyze(rows,split)
    report=folder/"summary.json.xz"
    if collect:
        report.write_bytes(lzma.compress(dumps(summary).encode("utf-8")))
    elif lzma.decompress(report.read_bytes()).decode("utf-8")!=dumps(summary):
        raise ValueError("replay mismatch")
    print(split, {k:v for k,v in summary.items() if k!="cases"})
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("smoke","collect","verify","freeze"))
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--split",choices=("dev","holdout"),default="dev")
    args=p.parse_args()
    if args.action=="smoke":
        result=smoke()
        (args.root/"smoke.json").write_text(dumps(result),encoding="utf-8")
        print(result)
        if not result["passed"]:
            raise ValueError("smoke failed")
    elif args.action=="freeze":
        if not json.loads(lzma.decompress((args.root/"dev/summary.json.xz").read_bytes()))["passed"]:
            raise ValueError("development gate failed")
        (args.root/"frozen.json").write_text(dumps(manifest(args.root)),encoding="utf-8")
        guard(args.root)
    else:
        if not json.loads((args.root/"smoke.json").read_bytes())["passed"]:
            raise ValueError("smoke failed")
        run(args.root,args.split,args.action=="collect")


if __name__=="__main__":
    main()
