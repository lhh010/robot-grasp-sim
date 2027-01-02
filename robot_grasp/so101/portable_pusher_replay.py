"""Check alpha.93/94 development archives across math libraries."""
import json
import lzma
import math

from robot_grasp.so101 import physical_displacement, planar_pusher


def compare(actual, expected):
    """Permit roundoff only in the per-case neighbor angle, never in aggregates."""
    differences = []
    key = "neighbor_rotation_deg"
    cases = []
    for i, (a, b) in enumerate(zip(actual["cases"], expected["cases"], strict=True)):
        x, y = a[key], b[key]
        if not (type(x) is type(y) is float and math.isclose(x, y, rel_tol=0, abs_tol=1e-14)):
            raise ValueError(f"angle drift in case {i}")
        if x != y:
            differences.append(abs(x - y))
        cases.append({**a, key: y})
    def canonical(data):
        return json.dumps(data, sort_keys=True, allow_nan=False)

    if canonical({**actual, "cases": cases}) != canonical(expected):
        raise ValueError("replay drift outside neighbor angle")
    return len(differences), max(differences, default=0.)


def verify(study):
    folder = study.ROOT / "dev"
    rows = [row for path in sorted(folder.glob("[0-9]*.xz"))
            for row in json.loads(lzma.decompress(path.read_bytes()))]
    probe = json.loads(lzma.decompress((study.g.ROOT / "probe.xz").read_bytes()))
    result = study.analyze(rows, "dev", probe)
    actual = json.loads(json.dumps(result, allow_nan=False))
    return compare(actual, json.loads((folder / "summary.json").read_bytes()))


if __name__ == "__main__":
    for module in (physical_displacement, planar_pusher):
        print(module.ROOT, "changed angles, maximum difference (deg)", verify(module))
