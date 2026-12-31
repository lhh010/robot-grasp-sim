"""Post-hoc saturation audit. No scores are recalibrated."""
import json
import lzma
import numpy as np

from robot_grasp.so101 import joint_load as j


def audit():
    rows = [r for p in sorted((j.ROOT/"dev").glob("*.xz"))
            for r in json.loads(lzma.decompress(p.read_bytes()))]
    if [tuple(r["args"]) for r in rows] != j.jobs("dev"):
        raise ValueError("incomplete data")
    result = []
    for start in range(0, 1150, 200):
        stop = min(start+200, 1150)
        trace = [x for r in rows for x in r["trace"]
                 if start < (x[0]-r["plan"]["close"])*2 <= stop]
        hit = np.abs(np.asarray([[x[5],x[6]] for x in trace])) >= 2.94-1e-6
        mass = [j.apparent(np.subtract(x[5],x[6]), np.asarray(x[7]))*1000
                for x in trace if np.linalg.norm(x[7]) >= .15]
        result.append(dict(start_ms=start, stop_ms=stop, n=len(trace),
                           joint_counts=hit.sum(axis=0).tolist(),
                           any_saturation=int(hit.any(axis=(1,2)).sum()),
                           mass_p10_p90_g=np.quantile(mass,[.1,.9]).tolist()))
    return result


if __name__ == "__main__":
    print(json.dumps(audit(), allow_nan=False))
