"""Image-only inference from a calibrated, vertical pinhole RGB-D camera."""
from robot_grasp.paths import WEIGHTS_DIR
from dataclasses import dataclass, asdict

import numpy as np

SHAPES = ("cube", "bar", "round")
MODEL = WEIGHTS_DIR / "shape_rgbd.npz"
HEIGHT, WIDTH = 320, 384
CAMERA = (.49, -.15, .39)
FOV = 40.
FOCAL = HEIGHT / (2*np.tan(np.radians(FOV/2)))


@dataclass(frozen=True)
class Detection:
    shape: str
    x: float
    y: float
    top: float
    yaw: float

    def record(self):
        return {k: (v if k == "shape" else round(float(v), 7)) for k,v in asdict(self).items()}


class NoDetection(ValueError):
    pass


def project(x, y, z):
    f = FOCAL/(CAMERA[2]-z)
    return (WIDTH-1)/2 + f*(x-CAMERA[0]), (HEIGHT-1)/2 - f*(y-CAMERA[1])


def geometry(rgb, depth):
    if rgb.shape != (HEIGHT, WIDTH, 3) or depth.shape != (HEIGHT, WIDTH):
        raise ValueError("Unexpected camera resolution")
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    # Validate the pad color, but retain specular highlights in the depth silhouette.
    cyan = (b > r+35) & (g > r+30)
    mask = (depth > CAMERA[2]-.055) & (depth < CAMERA[2]-.03)
    v, u = np.nonzero(mask)
    if len(u) < 500 or np.count_nonzero(mask & cyan) < 100:
        raise NoDetection("Incomplete RGB-D foreground")
    if min(u) < 2 or min(v) < 2 or max(u) >= WIDTH-2 or max(v) >= HEIGHT-2:
        raise NoDetection("Truncated object")
    d = depth[v, u].astype(float)
    top = CAMERA[2]-np.median(d[~cyan[v,u]])
    if not np.isfinite(top):
        raise NoDetection("Missing central surface")
    points = np.column_stack((u-(WIDTH-1)/2, (HEIGHT-1)/2-v))*d[:,None]/FOCAL
    # The two elastic faces give a grasp axis even on a square silhouette.
    pads = points[cyan[v,u]]
    axes = np.linalg.eigh(np.cov(pads.T))[1]
    vh = np.linalg.eigh(np.cov(points.T))[1][:,::-1].T
    long = vh[0]
    radii = np.linalg.norm(points-points.mean(axis=0), axis=1)
    length, width = np.ptp(points @ vh.T, axis=0)
    area = len(points)*((CAMERA[2]-top)/FOCAL)**2
    features = np.array([length, width, np.sqrt(area), radii.std(),
                         area/(length*width), np.percentile(radii, 98)])
    return features, points, axes, long, top


def infer(rgb, depth, weights):
    features, points, pad_axes, long, top = geometry(rgb, depth)
    scores = (features-weights["center"])/weights["scale"] @ weights["w"] + weights["b"]
    shape = SHAPES[int(scores.argmax())]
    axis = long
    if shape == "cube":
        # The fourth moment resolves square edges, pad colors select the grasp side.
        x, y = (points-points.mean(axis=0)).T
        theta = np.angle(-np.mean((x+1j*y)**4))/4
        axes = np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])
        axis = axes[np.argmax(abs(axes @ pad_axes[:,0]))]
    yaw = (np.degrees(np.arctan2(axis[1], axis[0]))+90)%180-90
    basis = np.array([axis, [-axis[1], axis[0]]])
    lo, hi = np.percentile(points @ basis.T, [.2, 99.8], axis=0)
    x, y = CAMERA[:2] + (lo+hi)/2 @ basis
    return Detection(shape, float(x), float(y), float(top), float(yaw))


def fit(features, labels):
    x, y = np.asarray(features), np.eye(len(SHAPES))[labels]
    center, scale = x.mean(0), x.std(0).clip(1e-8)
    x = (x-center)/scale
    w, b = np.zeros((x.shape[1], y.shape[1])), np.zeros(y.shape[1])
    for _ in range(900):
        z = x @ w+b
        p = np.exp(z-z.max(1, keepdims=True))
        grad = (p/p.sum(1, keepdims=True)-y)/len(x)
        w -= .25*(x.T @ grad+.0005*w)
        b -= .25*grad.sum(0)
    return dict(center=center, scale=scale, w=w, b=b)


def load_model():
    with np.load(MODEL, allow_pickle=False) as f:
        return dict(f)
