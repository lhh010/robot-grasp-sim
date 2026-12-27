"""Stationary depth-only candidate widths for identity-disjoint procedural fixtures."""
import argparse
from dataclasses import asdict, dataclass
import gzip
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

PIXELS = 320
ROI = 20
CAM = (.39, -.12, .26)
FOV = 36.
FOCAL = PIXELS / (2 * np.tan(np.deg2rad(FOV / 2)))
MAX_OPEN = .064
ALLOWANCE = .004
DEV = tuple(range(5881000, 5881004))
HOLDOUT = tuple(range(5880100, 5880112))


@dataclass(frozen=True)
class Fixture:
    key: str
    shape: str
    dimensions_mm: tuple


DEV_OBJECTS = (
    Fixture("d_cube40", "box", (40, 40, 40)),
    Fixture("d_rect32_50", "box", (50, 32, 40)),
    Fixture("d_rect57_72", "box", (72, 57, 45)),
    Fixture("d_wide72_82", "box", (82, 72, 45)),
)
HOLDOUT_OBJECTS = (
    Fixture("h_tall32_48", "box", (48, 32, 62)),
    Fixture("h_rect45_56", "box", (56, 45, 34)),
    Fixture("h_square43", "box", (43, 43, 40)),
    Fixture("h_near61_70", "box", (70, 61, 43)),
    Fixture("h_wide76_84", "box", (84, 76, 45)),
    Fixture("h_cylinder48", "cylinder", (48, 48, 55)),
)


def axial(degrees):
    return float((degrees + 90) % 180 - 90)


def heading_error(a, b):
    return abs(axial(a-b))


def candidate(xy, center, top, yaw):
    yaw = axial(yaw)
    r = np.deg2rad(yaw)
    close_axis = np.array([-np.sin(r), np.cos(r)])
    raw = float(np.ptp(xy @ close_axis))
    pixel = (CAM[2] - top) / FOCAL
    width = raw + 2 * pixel
    request = width + ALLOWANCE
    return dict(xy_m=center.tolist(), yaw_deg=yaw, tcp_z_guess_m=top/2,
                raw_span_m=raw, pixel_expanded_span_m=width,
                requested_open_m=request, width_pass=bool(request <= MAX_OPEN))


def world_xy(u, v, d):
    """Reconstruct calibrated world XY for ROI depth samples."""
    return np.c_[CAM[0]+(u+ROI-(PIXELS-1)/2)*d/FOCAL,
               CAM[1]+((PIXELS-1)/2-v-ROI)*d/FOCAL]


def propose(depth):
    """Only raw axial depth and fixed camera calibration; no fixture metadata."""
    depth = np.asarray(depth)
    if depth.shape != (PIXELS, PIXELS):
        raise ValueError("wrong depth shape")
    roi = depth[ROI:-ROI, ROI:-ROI]
    invalid = ~np.isfinite(roi) | (roi <= 0)
    if np.any(invalid):
        return dict(status="invalid_roi", invalid_pixels=int(invalid.sum()), count=0, plans={})
    z = CAM[2] - roi
    v, u = np.nonzero(z > .005)
    if len(v) < 150:
        return dict(status="insufficient_foreground", invalid_pixels=0, count=len(v), plans={})
    if (np.any(z[v, u] >= .100) or min(u.min(), v.min()) < 2
            or max(u.max(), v.max()) >= len(roi)-2):
        return dict(status="outside_envelope", invalid_pixels=0, count=len(v), plans={})
    d = roi[v, u].astype(float)
    xy = world_xy(u, v, d)
    top = float(np.median(CAM[2]-d))
    center = (xy.min(0)+xy.max(0))/2
    val, vec = np.linalg.eigh(np.cov(xy.T))
    ratio = float(val[-1]/max(val[0], 1e-12))
    resolved = ratio >= 1.20
    yaw = axial(np.degrees(np.arctan2(vec[1,-1],vec[0,-1]))) if resolved else 0.
    return dict(status="proposed", invalid_pixels=0, count=len(v), top_m=top,
                center_m=center.tolist(), anisotropy=ratio, heading_resolved=bool(resolved),
                plans={"fixed": [candidate(xy, center, top, a) for a in (0., 90.)],
                       "oriented": [candidate(xy, center, top, a) for a in (yaw, yaw+90.)]})


def pose(seed):
    rng = np.random.default_rng(seed)
    return np.array(CAM[:2])+rng.uniform(-.01,.01,2), float(rng.uniform(-30,30))


def scene(item):
    size = '' if item is None else (
        f'size="{item.dimensions_mm[0]/2000} {item.dimensions_mm[1]/2000} {item.dimensions_mm[2]/2000}"'
        if item.shape == "box" else f'size="{item.dimensions_mm[0]/2000} {item.dimensions_mm[2]/2000}"')
    obj = '' if item is None else f'<body name="item"><freejoint/><geom name="shape" type="{item.shape}" {size} mass=".05"/></body>'
    return mj.MjModel.from_xml_string(f'''<mujoco><visual><global offwidth="320" offheight="320"/></visual>
    <worldbody><geom name="desk" type="box" pos=".39 -.12 -.035" size=".49 .43 .035"/>
    <camera name="overhead" pos="{CAM[0]} {CAM[1]} {CAM[2]}" quat="1 0 0 0" fovy="{FOV}"/>
    {obj}</worldbody></mujoco>''')


def capture(m, d, renderer, item, seed):
    xy, yaw = pose(seed)
    mj.mj_resetData(m, d)
    if item is not None:
        d.qpos[:] = [*xy,item.dimensions_mm[2]/2000,np.cos(np.deg2rad(yaw)/2),0,0,np.sin(np.deg2rad(yaw)/2)]
    mj.mj_forward(m,d)
    q, t = d.qpos.copy(),d.time
    renderer.update_scene(d,camera="overhead")
    renderer.enable_depth_rendering()
    try:
        depth = renderer.render().astype("<f4",copy=True)
    finally:
        renderer.disable_depth_rendering()
    if t != d.time or not np.array_equal(q,d.qpos):
        raise RuntimeError("camera changed state")
    return depth


def true_width(item, object_yaw, grasp_yaw):
    if item.shape == "cylinder":
        return item.dimensions_mm[0]/1000
    r = np.deg2rad(grasp_yaw+90-object_yaw)
    return (abs(np.cos(r))*item.dimensions_mm[0]+abs(np.sin(r))*item.dimensions_mm[1])/1000


def evaluate(depth, item, seed, mode):
    result = propose(depth)
    xy,yaw = pose(seed)
    row = dict(identity=None if item is None else item.key, seed=seed, mode=mode,
               truth=None if item is None else dict(**asdict(item),xy_m=xy.tolist(),yaw_deg=yaw),
               depth_sha256=hashlib.sha256(np.asarray(depth,dtype="<f4").tobytes()).hexdigest(),
               observation=result)
    if result["status"] == "proposed" and item is not None:
        result["center_error_m"] = float(np.linalg.norm(np.asarray(result["center_m"])-xy))
        result["top_error_m"] = result["top_m"]-item.dimensions_mm[2]/1000
        if item.shape=="box" and item.dimensions_mm[0]/item.dimensions_mm[1]>=1.2:
            result["heading_error_deg"] = heading_error(result["plans"]["oriented"][0]["yaw_deg"],yaw) if result["heading_resolved"] else None
        for plans in result["plans"].values():
            for p in plans:
                width = true_width(item,yaw,p["yaw_deg"])
                p.update(true_span_m=float(width), truth_width_pass=bool(width+ALLOWANCE<=MAX_OPEN),
                         width_error_m=p["pixel_expanded_span_m"]-width)
    return row


def rows_and_depths(split):
    objects,seeds = (DEV_OBJECTS, DEV) if split=="dev" else (HOLDOUT_OBJECTS,HOLDOUT)
    for item in (*objects,None):
        m=scene(item)
        d=mj.MjData(m)
        with mj.Renderer(m, height=PIXELS, width=PIXELS) as renderer:
            for seed in seeds:
                depth=capture(m,d,renderer,item,seed)
                yield evaluate(depth,item,seed,"empty" if item is None else "clean"),depth
                if item is not None:
                    holed=depth.copy()
                    holed[144:176,144:176]=np.nan
                    yield evaluate(holed,item,seed,"hole"),holed


def summary(rows):
    clean=[r for r in rows if r["mode"]=="clean"]
    result=dict(n=len(rows), clean=len(clean),
                proposed=sum(r["observation"]["status"]=="proposed" for r in clean),
                refused_hole=sum(r["mode"]=="hole" and r["observation"]["status"]=="invalid_roi" for r in rows),
                refused_empty=sum(r["mode"]=="empty" and r["observation"]["status"]=="insufficient_foreground" for r in rows),
                by_identity={})
    for ident in sorted({r["identity"] for r in clean}):
        ss=[r["observation"] for r in clean if r["identity"]==ident]
        pp=[r for r in ss if r["status"]=="proposed"]
        h=[p["heading_error_deg"] for p in pp if p.get("heading_error_deg") is not None]
        record=dict(n=len(ss),proposed=len(pp),resolved=sum(p["heading_resolved"] for p in pp),
                    center_max_mm=1000*max((p["center_error_m"] for p in pp),default=0),
                    top_abs_max_mm=1000*max((abs(p["top_error_m"]) for p in pp),default=0),
                    heading_measured=len(h),heading_max_deg=max(h,default=None))
        for strategy in ("fixed","oriented"):
            per=[p["plans"][strategy] for p in pp]
            flat=[p for plan in per for p in plan]
            record[strategy]=dict(candidates=len(flat),
                true_eligible=sum(p["truth_width_pass"] for p in flat),
                accepted=sum(p["width_pass"] for p in flat),
                false_accept=sum(p["width_pass"] and not p["truth_width_pass"] for p in flat),
                false_reject=sum(not p["width_pass"] and p["truth_width_pass"] for p in flat),
                scene_admitted=sum(any(p["width_pass"] for p in plan) for plan in per),
                scene_correct_admitted=sum(any(p["width_pass"] and p["truth_width_pass"] for p in plan) for plan in per),
                mean_abs_span_error_mm=1000*float(np.mean([abs(p["width_error_m"]) for p in flat])) if flat else None,
                max_abs_span_error_mm=1000*max((abs(p["width_error_m"]) for p in flat),default=0))
        result["by_identity"][ident]=record
    return result


def integrity(rows, split):
    objects,seeds = (DEV_OBJECTS,DEV) if split=="dev" else (HOLDOUT_OBJECTS,HOLDOUT)
    keys={(i.key,s,m) for i in objects for s in seeds for m in ("clean","hole")} | {(None,s,"empty") for s in seeds}
    assert len(rows)==len(keys) and {(r["identity"],r["seed"],r["mode"]) for r in rows}==keys
    assert all(r["observation"]["status"]=="invalid_roi" for r in rows if r["mode"]=="hole")
    assert all(r["observation"]["status"]=="insufficient_foreground" for r in rows if r["mode"]=="empty")


def replay_matches(actual, expected, portable=False, field=""):
    """Compare JSON values, preserving types, row order, hashes and decisions."""
    if type(actual) is not type(expected):
        return False
    if isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(
            replay_matches(actual[k], expected[k], portable, k) for k in actual)
    if isinstance(actual, list):
        return len(actual) == len(expected) and all(
            replay_matches(a, b, portable) for a, b in zip(actual, expected))
    if portable and isinstance(actual, float):
        if field in {"anisotropy", "yaw_deg", "heading_error_deg"}:
            return abs(actual - expected) <= 1e-12
        if field in {"true_span_m", "width_error_m", "raw_span_m",
                     "pixel_expanded_span_m", "requested_open_m"}:
            return abs(actual - expected) <= 1e-15
    return actual == expected


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--split",choices=("dev","holdout"))
    mode.add_argument("--read",type=Path,help="archive directory")
    p.add_argument("--portable", action="store_true", help="allow roundoff in derived PCA and width fields on replay")
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    if a.portable and not a.read:
        p.error("--portable requires --read")
    a.out.mkdir(parents=True,exist_ok=True)
    if a.read:
        old=json.loads((a.read/"rows.json").read_text())
        split=old["split"]
        objects={i.key:i for i in DEV_OBJECTS+HOLDOUT_OBJECTS}
        objects[None]=None
        data=gzip.decompress((a.read/"depth.f32.gz").read_bytes())
        depths=np.frombuffer(data,dtype="<f4").reshape(-1,PIXELS,PIXELS)
        if len(depths)!=len(old["rows"]):
            raise ValueError("depth count mismatch")
        rows=[evaluate(d,objects[r["identity"]],r["seed"],r["mode"]) for d,r in zip(depths,old["rows"])]
        if not replay_matches(json.loads(json.dumps(rows,allow_nan=False)), old["rows"], a.portable):
            raise ValueError("raw archive replay mismatch")
    else:
        split=a.split
        rows=[]
        with (a.out/"depth.f32.gz").open("wb") as file, gzip.GzipFile(fileobj=file,mode="wb",mtime=0,filename="") as gz:
            for row,depth in rows_and_depths(split):
                rows.append(row)
                gz.write(depth.tobytes())
    integrity(rows,split)
    def write(name, obj):
        (a.out/name).write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n")
    write("rows.json",dict(split=split,rows=rows))
    write("summary.json",summary(rows))
    print(json.dumps(summary(rows),indent=2,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
