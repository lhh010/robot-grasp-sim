"""Verify the frozen alpha.48–57 evidence without running a new physics trial.

Run from the project root with the project interpreter. All regenerated files
stay in a temporary directory inside the project's ignored __pycache__.
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

SERIES = (
    "placement_descent", "descent_timing", "descent_guard", "uniform_descent",
    "narrow_guard", "common_placement", "rigid_drive", "surface_drive",
    "tactile_drive", "tactile_timing",
)


def check_files(manifest):
    lines = manifest.read_text(encoding="utf8").splitlines()
    if not lines:
        raise ValueError(f"empty manifest {manifest}")
    for line in lines:
        digest, name = line.split(maxsplit=1)
        if sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"hash mismatch {name}")
    return len(lines)


def replay(task):
    base, name, split = task
    src = Path("experiments") / name / split
    dst = base / name / split
    cmd = [sys.executable, "-m", "robot_grasp.so101." + name,
           "--split", split, "--out", str(dst)]
    if name != "tactile_timing":
        cmd.extend(["--read", str(src)])
    subprocess.run(cmd, check=True)
    if (src / "summary.json").read_bytes() != (dst / "summary.json").read_bytes():
        raise ValueError(f"summary mismatch {name}/{split}")
    return name, split


def main():
    count = sum(check_files(Path("experiments") / name / "frozen.sha256") for name in SERIES)
    raw = check_files(Path("experiments/placement_descent/data.sha256"))
    print(f"Verified {count} frozen entries and {raw} alpha.48 archive entries")
    cache = Path("__pycache__")
    cache.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=cache) as temp, ThreadPoolExecutor(2) as pool:
        tasks = [(Path(temp), n, split) for n in SERIES for split in ("dev", "holdout")]
        for name, split in pool.map(replay, tasks):
            print(f"{name}/{split} identical", flush=True)


if __name__ == "__main__":
    main()
