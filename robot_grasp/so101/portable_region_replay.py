"""Cross-platform archive check for the frozen rotated-scale studies."""
import argparse
import json
import lzma
import math

from robot_grasp.so101 import rotated_scale, sparse_rotated_scale

STUDIES = {"80": rotated_scale, "81": sparse_rotated_scale}
COEFFICIENT_ATOL = 5e-14


def compare(actual, expected, path=()):
    """Only the fitted normal and intercept may differ at roundoff scale."""
    if type(actual) is not type(expected):
        raise ValueError(f"type mismatch at {path}")
    if isinstance(actual, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"field mismatch at {path}")
        pairs = ((k, actual[k], expected[k]) for k in actual)
    elif isinstance(actual, list):
        if len(actual) != len(expected):
            raise ValueError(f"length mismatch at {path}")
        pairs = ((i, x, y) for i, (x, y) in enumerate(zip(actual, expected)))
    else:
        if isinstance(actual, float) and not (math.isfinite(actual) and math.isfinite(expected)):
            raise ValueError(f"nonfinite field at {path}")
        if actual == expected:
            return 0, 0.
        if (isinstance(actual, float) and len(path) == 6 and path[0] == "devices"
                and path[3] in ("lines", "corners", "full")
                and path[4] in range(4) and path[5] in range(3)
                and abs(actual - expected) <= COEFFICIENT_ATOL):
            return 1, abs(actual - expected)
        raise ValueError(f"replay drift at {path}")
    count, worst = 0, 0.
    for key, x, y in pairs:
        n, diff = compare(x, y, path + (key,))
        count += n
        worst = max(worst, diff)
    return count, worst


def verify(study, split):
    root = study.ROOT
    study.check_dev(root)
    folder = root / split
    rows = [x for p in sorted(folder.glob("[0-9]*.xz"))
            for x in json.loads(lzma.decompress(p.read_bytes()))]
    probe = json.loads(lzma.decompress((root / "probe.xz").read_bytes()))
    result = study.analyze(rows, probe, split)
    actual = json.loads(json.dumps(result, allow_nan=False))
    return compare(actual, json.loads((folder / "summary.json").read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("--split", choices=("dev", "holdout"), default="dev")
    args = parser.parse_args()
    print("changed coefficients, maximum absolute difference", verify(STUDIES[args.study], args.split))
