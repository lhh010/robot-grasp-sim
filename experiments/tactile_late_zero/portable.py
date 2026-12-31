"""Cross-platform check of the frozen alpha.61 development archive."""
import json
import math

from robot_grasp.so101 import tactile_late_zero as m


def compare(actual, expected, path=()):
    if type(actual) is not type(expected):
        raise ValueError(path)
    if isinstance(actual, dict):
        if actual.keys() != expected.keys():
            raise ValueError(path)
        return sum(compare(actual[k], expected[k], (*path, k)) for k in actual)
    if isinstance(actual, list):
        return sum(compare(a, b, (*path, i)) for i, (a, b) in enumerate(zip(actual, expected, strict=True)))
    if isinstance(actual, float) and not math.isfinite(actual):
        raise ValueError(path)
    if actual == expected:
        return 0
    if (path[-3:] == ("scores", "drift", "allowance") and isinstance(actual, float)
            and math.isfinite(expected) and math.nextafter(expected, actual) == actual):
        return 1
    raise ValueError(path)


def main():
    current = m.summarize(m.load("dev", m.ROOT))
    archive = json.loads((m.ROOT/"dev/summary.json").read_bytes())
    count = compare(current, archive)
    selection = json.loads((m.ROOT/"selection.json").read_bytes())
    if dict(gate=m.gate(current), limit_kg=m.LIMIT) != selection:
        raise ValueError("different decision")
    print("Verified development archive. Adjacent drift allowances:", count)


if __name__ == "__main__":
    main()
