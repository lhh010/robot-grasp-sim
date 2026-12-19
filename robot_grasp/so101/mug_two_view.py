"""Conservative second-view heading recovery for the SO-101 mug audit."""
import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from robot_grasp.robots.continuous_transfer import write_json
from robot_grasp.so101 import mug_handle_association as prior
from robot_grasp.so101.mug_depth_gate import estimate_open_mug
from robot_grasp.so101.mug_rgbd_planning import CAMERA, CAMERA_RECORD, PIXELS, NoEstimate

VIEW = "so101_mug_oblique"
POSITION = (.435, -.12, .26)
TARGET = (.39, -.12, .02)
FOV = 42.
XY_LIMIT = .003
RADIUS_LIMIT = .002
YAW_LIMIT = 12.
MISSING_EVIDENCE = {"no rim-linked handle", "no coherent rim component", "rim component truncated"}


@dataclass(frozen=True)
class Fused:
    xy_m: tuple[float, float] | None
    yaw_deg: float | None
    status: str


def difference(a, b):
    return abs((a-b+180.) % 360. - 180.)


def fuse(primary, secondary):
    """Require matching visible body cues before using a secondary-only angle."""
    if primary is None:
        return Fused(None,None,"no primary cup center")
    if secondary is None:
        return Fused(primary.xy_m,primary.yaw_deg,"primary only: secondary center unavailable")
    if (np.linalg.norm(np.subtract(primary.xy_m,secondary.xy_m)) > XY_LIMIT
            or abs(primary.radius_m-secondary.radius_m) > RADIUS_LIMIT):
        return Fused(primary.xy_m,None,"body evidence disagrees")
    if primary.yaw_deg is not None and secondary.yaw_deg is not None:
        if difference(primary.yaw_deg,secondary.yaw_deg)>YAW_LIMIT:
            return Fused(primary.xy_m,None,"heading evidence disagrees")
        alpha = primary.yaw_deg + ((secondary.yaw_deg-primary.yaw_deg+180.) % 360.-180.)/2
        return Fused(primary.xy_m,(alpha+180.)%360.-180.,"both headings")
    if primary.yaw_deg is not None and secondary.reason in MISSING_EVIDENCE:
        return Fused(primary.xy_m,primary.yaw_deg,"primary heading")
    if secondary.yaw_deg is not None and primary.reason in MISSING_EVIDENCE:
        return Fused(primary.xy_m,secondary.yaw_deg,"secondary fallback")
    return Fused(primary.xy_m,None,"missing or conflicting heading evidence")


def camera_rotation(position=POSITION,target=TARGET):
    z = np.asarray(position)-target
    z /= np.linalg.norm(z)
    x = np.cross([0.,1.,0.],z)
    x /= np.linalg.norm(x)
    return np.stack((x,np.cross(z,x),z),axis=1)


def world_points(depth, camera_pos, camera_rotation_matrix, fov):
    depth = np.asarray(depth)
    if depth.shape != (PIXELS,PIXELS):
        raise ValueError("wrong depth resolution")
    focal = PIXELS / (2*np.tan(np.deg2rad(fov/2)))
    axis = (np.arange(PIXELS)-(PIXELS-1)/2)/focal
    cc,rr = np.meshgrid(axis,-axis)
    return np.stack((cc*depth,rr*depth,-depth),axis=-1) @ camera_rotation_matrix.T + camera_pos


def render(e,renderer,name):
    q = e.d.qpos.copy()
    t = e.d.time
    renderer.update_scene(e.d,camera=name)
    renderer.enable_depth_rendering()
    try:
        depth=renderer.render().copy()
    finally:
        renderer.disable_depth_rendering()
    if t!=e.d.time or not np.array_equal(q,e.d.qpos):
        raise RuntimeError("render altered physical state")
    i=e.m.camera(name).id
    return depth,world_points(depth,e.d.cam_xpos[i],e.d.cam_xmat[i].reshape(3,3),e.m.cam_fovy[i])


@dataclass(frozen=True)
class PairCase:
    name: str
    scene: prior.Case
    missing: str | None = None


def case(name, missing=None, **kwargs):
    return PairCase(name,prior.Case(name,**kwargs),missing)


DEV = (
    case("clear"), case("detached",handle=False,neighbor=(18,.040,.007,.004,.013)),
    case("competing",neighbor=(-72,.040,.007,.005,.012)),
    case("compact",handle_shape=(.82,.86,.90)),
    case("wide_flat",handle_shape=(1.24,.73,1.07)),
    case("primary_seam","primary"), case("shared_seam","both"),
    case("occluder",neighbor=(0,.029,.007,.009,.006)),
)
HOLDOUT = (
    case("clear"), case("bare",handle=False),
    case("detached",handle=False,neighbor=(-15,.043,.008,.0045,.014)),
    case("competing",neighbor=(-63,.043,.0075,.0045,.014)),
    case("projected_edge",neighbor=(64,.026,.006,.004,.013)),
    case("compact_new",handle_shape=(.78,.90,.94)),
    case("wide_flat_new",handle_shape=(1.27,.69,1.01)),
    case("independent_random","independent"), case("primary_seam","primary"),
    case("shared_seam","both"), case("occluder",neighbor=(0,.031,.007,.009,.006)),
)
SPLITS = {"development":(range(5270100,5270104),DEV),
          "holdout":(range(5290100,5290112),HOLDOUT)}


def make_scene(scene):
    robot_spec=prior.bench.robot_spec
    def add_view(arm):
        spec=robot_spec(arm)
        q=np.empty(4)
        mj.mju_mat2Quat(q,camera_rotation().ravel())
        spec.worldbody.add_camera(name=VIEW,pos=POSITION,quat=q,fovy=FOV)
        return spec
    with patch.object(prior.bench,"robot_spec",add_view):
        return prior.make_fixture(scene)


def set_fixture(e,scene,seed):
    e.reset(seed)
    theta=np.deg2rad(e.yaw)
    if scene.neighbor:
        angle,distance,_,_,half_z=scene.neighbor
        a=theta+np.deg2rad(angle)
        i=e.m.body("neighbor").mocapid[0]
        bottom=.036 if scene.name=="occluder" else 0.
        e.d.mocap_pos[i]=[*(e.start+distance*np.array([np.cos(a),np.sin(a)])),half_z+bottom]
        e.d.mocap_quat[i]=[np.cos(a/2),0,0,np.sin(a/2)]
        mj.mj_forward(e.m,e.d)


def erase(depth, world, mode, e, seed, view):
    if mode=="independent":
        rng=np.random.default_rng([seed,35,view])
        depth[(world[...,2]>.004)&(rng.random(depth.shape)<.12)]=np.nan
    if mode=="both" or (mode=="primary" and view==0):
        a=np.deg2rad(e.yaw)
        xy=world[...,:2]-e.start
        radial=xy@np.array([np.cos(a),np.sin(a)])
        lateral=xy@np.array([-np.sin(a),np.cos(a)])
        depth[(world[...,2]>.004)&(np.abs(radial-.022)<.0022)&(np.abs(lateral)<.010)]=np.nan


def run_case(e,renderer,c,seed):
    set_fixture(e,c.scene,seed)
    p=[]
    diagnostics=[]
    for i,name in enumerate((CAMERA,VIEW)):
        depth,world=render(e,renderer,name)
        erase(depth,world,c.missing,e,seed,i)
        diag={}
        if i==0:
            try:
                old=estimate_open_mug(depth)
                v033=prior.score((old.x_m,old.y_m),old.yaw_deg,None,e,c.scene)
            except NoEstimate as exc:
                v033=prior.score(None,None,str(exc),e,c.scene)
        try:
            obs=prior.estimate_associated(depth,world_xyz=world if i else None,diagnostics=diag)
            p.append(obs)
            rec=prior.score(obs.xy_m,obs.yaw_deg,obs.reason,e,c.scene)
        except NoEstimate as exc:
            p.append(None)
            rec=prior.score(None,None,str(exc),e,c.scene)
        diagnostics.append(dict(rec,details=diag))
    f=fuse(*p)
    return dict(case=c.name,seed=seed,has_handle=c.scene.handle,
                truth_xy_m=e.start.tolist(),truth_yaw_deg=e.yaw if c.scene.handle else None,
                v033=v033,primary=diagnostics[0],secondary=diagnostics[1],
                fused=prior.score(f.xy_m,f.yaw_deg,f.status,e,c.scene))


def run(split):
    seeds,cases=SPLITS[split]
    for c in cases:
        e=make_scene(c.scene)
        with mj.Renderer(e.m,PIXELS,PIXELS) as renderer:
            for seed in seeds:
                yield run_case(e,renderer,c,seed)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=SPLITS)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rows=list(run(args.split))
    for i in range(0,len(rows),36):
        write_json(args.out/f"{args.split}_{i//36+1:02}.json",rows[i:i+36])
    seeds,cases=SPLITS[args.split]
    write_json(args.out/(args.split+"_protocol.json"),dict(
        cameras=[CAMERA_RECORD,dict(name=VIEW,position_m=POSITION,target_m=TARGET,fov_y_deg=FOV)],
        xy_limit_m=XY_LIMIT,radius_limit_m=RADIUS_LIMIT,yaw_limit_deg=YAW_LIMIT,
        seeds=list(seeds),cases=[asdict(c) for c in cases]))


if __name__=="__main__":
    main()
