"""Recount archived votes from summary.json. No simulation or controller changes."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCES = {
    "alpha.67": "load_discriminant/holdout",
    "alpha.73": "load_confirmation/holdout",
    "alpha.95": "region_feasibility",
    "alpha.96": "dual_plate_transfer/dev",
}


def recount(cases, vote, totals, per_mass):
    """Check class denominators, unique jobs and exact agreement with the archive."""
    jobs = [tuple(c.get("job") or c["args"]) for c in cases]
    if len(set(jobs)) != len(jobs) or Counter(j[5] for j in jobs) != {135: per_mass, 155: per_mass}:
        raise ValueError("unexpected archived cohort")
    votes = [vote(c) for c in cases]
    if any(v is not None and type(v) is not bool for v in votes):
        raise ValueError("invalid archived vote")
    yes = Counter(job[5] for job, v in zip(jobs, votes, strict=True) if v is True)
    counts = dict(light=yes[135], heavy_as_light=yes[155], missing=votes.count(None))
    if any(totals[k] != value for k, value in counts.items()):
        raise ValueError("archived counts disagree with individual votes")
    return dict(per_mass=per_mass, **counts)


def audit():
    result = {"scope": "summary.json case recount only, no physics rerun"}
    for version, folder in SOURCES.items():
        path = ROOT.parent / folder / "summary.json"
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        data = json.loads(raw)
        result[version] = entry = dict(source=f"{folder}/summary.json", sha256=sha256(raw).hexdigest())
        cases = data["cases"]
        if version in ("alpha.67", "alpha.73"):
            streams = (("shared_drift", "learned"),) if version == "alpha.67" else (
                ("both_drift", "confirmed"), ("both_step", "confirmed"))
            for stream, mode in streams:
                entry[stream] = recount(cases, lambda c: c[stream][mode],
                                        data["totals"][stream][mode], 120)
        elif version == "alpha.95":
            group = data["groups"]["156"]["all"]
            entry["arbitrary_156mm"] = recount(
                cases, lambda c: c["sizes"]["156"]["bounds"]["arbitrary"]["vote"],
                group["arbitrary"], 72)
            usable = sum(c["sizes"]["156"]["inside"] and c["relative_mm"] is not None
                         and c["relative_mm"] >= 40 for c in cases)
            if usable != group["usable40"] or group["n"] != len(cases):
                raise ValueError("156 mm feasibility mismatch")
            entry.update(n=len(cases), usable40=usable)
        else:
            for name, stream, n in (("all", "stress", 36), ("isolated", "common_low", 12)):
                subset = [c for c in cases if name == "all" or c["job"][-2] == name]
                entry[f"{name}_{stream}"] = recount(
                    subset, lambda c: c["streams"][stream]["checked"],
                    data["groups"][name][stream]["checked"], n)
    return result


def verify():
    result = audit()
    if result != json.loads((ROOT / "preflight.json").read_bytes()):
        raise ValueError("historical counterexamples changed")
    return result


if __name__ == "__main__":
    print(json.dumps(verify(), sort_keys=True, indent=2))
