"""Small household proxies in three separated, calibrated depth-camera lanes."""
import mujoco as mj
import numpy as np

from robot_grasp.clutter.clutter import PREFIXES
from robot_grasp.core.grasp import START
from robot_grasp.vision.rgbd import CAMERA, Detection, FOCAL, WIDTH, HEIGHT

# Total mass, friction, jaw-axis spring stiffness, appearance.
PROPERTIES = {
    "ball": (.043,1.48,190.,[.98,.22,.16,1]),
    "egg": (.053,1.35,450.,[1.,.84,.58,1]),
    "bottle": (.068,1.36,300.,[.14,.60,.95,1]),
    "mug": (.075,1.38,460.,[.12,.76,.59,1]),
}
SETS = {"bottle":("ball","egg","bottle"), "mug":("ball","egg","mug")}
LANES = np.array([.395,.49,.585])
G = mj.mjtGeom


def configure(spec,variant, *, scale=1., single=None):
    items = SETS[variant] if single is None else (single,)
    prefixes = PREFIXES[:len(items)]
    for prefix,name in zip(prefixes,items):
        # The compliant shells overlap inside one item. Only external contact
        # should compress them, never their own overlapping surfaces.
        spec.add_exclude(bodyname1=prefix+"face-1",bodyname2=prefix+"face1")
        if prefix==PREFIXES[2]:
            for side in (-1,1):
                spec.delete(spec.geom(f"{prefix}cap{side}"))
        body = spec.body(prefix+"cube")
        spec.body(prefix+"ballast").sites[0].rgba[3] = 0.
        core = spec.geom(prefix+"cube_geom")
        core.mass = .025
        core.condim = 6
        core.friction[2] = .004
        color = PROPERTIES[name][3]
        core.rgba[:] = color
        for side in (-1,1):
            face = spec.body(f"{prefix}face{side}")
            g = face.geoms[0]
            g.rgba[:] = color
            g.type = G.mjGEOM_ELLIPSOID
            g.condim = 6
            g.friction[2] = .004
            face.pos[:] = [0,side*.003,0]
            g.size[:] = [.0195,.017,.0195]
            if name=="egg":
                g.size[:] = [.027,.017,.0195]
            if name=="bottle":
                g.type = G.mjGEOM_CYLINDER
                g.size[:] = [.017,.019,0]
            if name=="mug":
                face.pos[:] = [0,side*.018,0]
                g.type = G.mjGEOM_BOX
                g.size[:] = [.008,.002,.019]
        if name in ("ball","egg"):
            core.type = G.mjGEOM_ELLIPSOID
            core.size[:] = [.020 if name=="ball" else .028,.014,.020]
        elif name=="bottle":
            core.type = G.mjGEOM_CYLINDER
            core.size[:] = [.014,.020,0]
            for z,r,h,c in ((.021,.013,.003,color),(.027,.008,.004,[.72,.9,1,1]),
                            (.033,.009,.003,[.05,.14,.65,1]),(.003,.0145,.005,[.87,.97,1,1])):
                body.add_geom(type=G.mjGEOM_CYLINDER,pos=[0,0,z],size=[r,h,0],mass=0,rgba=c)
            for z,h,c in ((.002,.005,[.8,.94,1,1]),(-.002,.001,[.04,.33,.72,1])):
                body.add_site(type=G.mjGEOM_CYLINDER,pos=[0,0,z],size=[.0202,h,0],rgba=c)
        else:
            # Open cup: bottom, segmented rim/walls, compliant side panels and loop.
            core.type = G.mjGEOM_CYLINDER
            core.pos[:] = [0,0,-.018]
            core.size[:] = [.017,.002,0]
            core.mass = .005
            for i in range(16):
                if i in (4,12):
                    continue
                a = i*np.pi/8
                body.add_geom(name=f"{prefix}mug_wall_{i}",type=G.mjGEOM_BOX,pos=[.016*np.cos(a),.016*np.sin(a),.001],
                    quat=[np.cos(a/2),0,0,np.sin(a/2)],size=[.0014,.0034,.019],
                    rgba=color,mass=.020/14)
            for i in range(10):
                a,b = np.arange(i,i+2)*np.pi/10
                body.add_geom(name=f"{prefix}mug_handle_{i}",type=G.mjGEOM_CAPSULE,size=[.002,0,0],
                    fromto=[.016+.018*np.sin(u) if j==0 else 0 if j==1 else .012*np.cos(u)
                            for u in (a,b) for j in range(3)],rgba=color,mass=0)
    if scale != 1.:
        for prefix in prefixes:
            for suffix in ("cube", "face-1", "face1"):
                body = spec.body(prefix+suffix)
                if suffix.startswith("face"):
                    body.pos[:] *= scale
                for g in body.geoms:
                    g.pos[:] *= scale
                    g.size[:] *= scale
                    if np.isfinite(g.fromto[0]):
                        g.fromto[:] *= scale
                for site in body.sites:
                    site.pos[:] *= scale
                    site.size[:] *= scale
    return items


def place(env,seed):
    env.reset()
    rng = np.random.default_rng(seed)
    for x,prefix in zip(LANES,PREFIXES):
        xy = [x,START[1]]+rng.uniform([-.005,-.025],[.005,.025])
        env.d.joint(prefix+"cube_free").qpos[:] = [*xy,.020,1,0,0,0]
    mj.mj_forward(env.m,env.d)


def detect(depth,items, *, lanes=LANES, half_width=.034):
    # The fixture supplies category and orientation. Estimate xy from the
    # projected surface, ignoring the asymmetric handle and the table.
    v,u = np.nonzero((depth<.367)&(depth>.31))
    d = depth[v,u]
    x = CAMERA[0]+(u-(WIDTH-1)/2)*d/FOCAL
    y = CAMERA[1]-(v-(HEIGHT-1)/2)*d/FOCAL
    result = []
    for lane,name in zip(lanes,items):
        keep = (abs(x-lane)<half_width)&(abs(y-START[1])<.072)
        if keep.sum()<100:
            continue
        xx,yy = x[keep],y[keep]
        if name=="mug":
            cx = np.percentile(xx,1)+.017
        else:
            cx = np.mean(np.percentile(xx,[2,98]))
        cy = np.mean(np.percentile(yy,[2,98]))
        # All four models have a 40 mm grasp band below any neck or cap.
        result.append(Detection(name,float(cx),float(cy),.040,0.))
    return result
