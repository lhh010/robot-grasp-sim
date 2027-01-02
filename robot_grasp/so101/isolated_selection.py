"""Choose one visibly isolated, authorized target. No simulator state or arm I/O."""
import numpy as np

PIXELS = 288
FOV = 58.
FOCAL = PIXELS / (2 * np.tan(np.deg2rad(FOV / 2)))
VIEWS = ("front", "left", "right")
MODES = ("order", "checked", "rank", "fixed", "active")
TAGS = ("red", "blue")
MAX_OPEN_MM = 64.


def camera(view):
    """Return camera origin in mm and MuJoCo camera axes in the table frame."""
    origin = np.array({"front": (0., -330., 305.), "left": (-295., -170., 300.),
                       "right": (295., -170., 300.)}[view])
    z = origin - [0., 25., 25.]
    z /= np.linalg.norm(z)
    x = np.cross([0., 0., 1.], z)
    x /= np.linalg.norm(x)
    return origin, np.stack((x, np.cross(z, x), z), axis=1)


def cloud(frame, view):
    """Decode aligned RGB8 and axial depth in tenths of a millimetre."""
    if not isinstance(frame, (list, tuple)) or len(frame) != 2:
        return None
    rgb, depth = map(np.asarray, frame)
    if (rgb.shape != (PIXELS, PIXELS, 3) or rgb.dtype != np.uint8 or
            depth.shape != (PIXELS, PIXELS) or depth.dtype != np.uint16):
        return None
    v, u = np.nonzero((depth > 0) & (depth < 10000))
    if not len(u):
        return None
    z = depth[v, u].astype(float) * .1
    p = (PIXELS - 1) / 2
    origin, axes = camera(view)
    xyz = np.column_stack(((u-p)*z/FOCAL, (p-v)*z/FOCAL, -z)) @ axes.T + origin
    rgb = rgb[v, u].astype(float)
    masks = [(rgb[:, i] > 55) & (rgb[:, i] > 1.6 * np.max(np.delete(rgb, i, axis=1), axis=1))
             for i in (0, 1, 2)]
    return dict(red=xyz[masks[0]], blue=xyz[masks[2]], green=xyz[masks[1]],
                high=xyz[(xyz[:, 2] > 90) & (xyz[:, 1] < 0)])


def candidate(obs, tag):
    """Require an unambiguous marker and a symmetric, visible top surface."""
    points = obs[tag]
    if len(points) < 10 or np.max(np.ptp(points, axis=0)) > 21:
        return None
    marker = np.median(points, axis=0)
    center, height = marker[:2], marker[2] - 1.
    if not (25 < height < 75 and abs(center[0]) < 120 and abs(center[1]) < 90):
        return None
    body = obs["green"]
    nearby = body[np.max(np.abs(body[:, :2] - center), axis=1) < 32]
    top = nearby[np.abs(nearby[:, 2] - height) <= 1., :2] - center
    if len(top) < 40:
        return None
    lo, hi = -top.min(axis=0), top.max(axis=0)
    if np.min([lo, hi]) < 10 or np.max(np.abs(lo - hi)) > 5:
        return None
    half = np.maximum(lo, hi)
    opening = 2 * (half[0] + 4.5)
    if opening > MAX_OPEN_MM:
        return None
    # A low side wall and a footprint clear of the 4 mm seam are complementary
    # witnesses in this fixture. Neither proves isolation for arbitrary loads.
    foot = nearby[(nearby[:, 2] >= 1.) & (nearby[:, 2] <= 9.)]
    at_base = np.all(np.abs(foot[:, :2] - center) <= half + 3, axis=1)
    support_pixels = int(at_base.sum())
    gap = float(abs(center[1]) - half[1] - 2.)
    reason = "seam" if gap < 5 else "no_base" if support_pixels < 6 else "isolated"
    return dict(tag=tag, xy_mm=center.tolist(), opening_mm=float(opening),
                gap_mm=gap, base_pixels=support_pixels, reason=reason)


def choose(candidates, mode):
    if not candidates:
        return None
    if mode == "order":
        return candidates[0]
    if mode == "checked":
        candidates = candidates[:1]
    valid = [c for c in candidates if c["reason"] == "isolated"]
    return max(valid, key=lambda c: (c["gap_mm"], c["base_pixels"]), default=None)


def opposite(high):
    """Only high foreground in the first frame can affect the side request."""
    if len(high) >= 10 and np.median(high[:, 0]) > 0:
        return "left"
    return "right"


def select(read, mode="active"):
    """read(view) is lazy. A missing first frame closes the trial, with no retry."""
    if mode not in MODES:
        raise ValueError("unknown selection mode")
    trace = []
    view = "front"
    for _ in range(2):
        obs = cloud(read(view), view)
        if obs is None:
            trace.append(dict(view=view, candidates=[]))
            return dict(choice=None, reason="invalid_frame", trace=trace)
        candidates = [c for tag in TAGS if (c := candidate(obs, tag)) is not None]
        trace.append(dict(view=view, candidates=candidates))
        choice = choose(candidates, mode)
        if choice is not None:
            return dict(choice=choice, reason="selected", trace=trace)
        if view != "front" or mode not in ("fixed", "active"):
            break
        view = "right" if mode == "fixed" else opposite(obs["high"])
    reason = "isolation" if any(t["candidates"] for t in trace) else "identity_or_extent"
    return dict(choice=None, reason=reason, trace=trace)
