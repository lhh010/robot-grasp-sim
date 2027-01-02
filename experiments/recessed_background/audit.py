"""Generate compact offline metrics from the full archived per-probe replay."""
import collections
import json
import lzma
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def report(root=ROOT):
    summaries = {}
    for split in ("dev", "holdout"):
        s = json.loads(lzma.decompress((root/split/"summary.json.xz").read_bytes()))
        counter, edges = collections.Counter(), collections.Counter()
        for c in s["cases"]:
            h, b = c["hidden"], c["shown"]
            counter["cases"] += 1
            counter["legacy_false_valid"] += sum(c[m]["validity"][v]["legacy_no_return"]
                                                 for m in ("hidden","shown") for v in ("top","low"))
            edges[str((c["job"][-2],c["job"][-1],h["diagnostic_columns"],b["diagnostic_columns"]))] += 1
            counter["first_attempt_available"] += bool(h["audit"] and b["audit"])
            if not h["audit"] or not b["audit"]:
                continue
            hp, bp = h["audit"][0]["probes"], b["audit"][0]["probes"]
            if [(r.get("pixel"),r.get("probe_m")) for r in hp] != [(r.get("pixel"),r.get("probe_m")) for r in bp]:
                counter["mismatched_first_probes"] += 1
                continue
            counter["paired_first_probes"] += len(hp)
            for a, z in zip(hp,bp):
                counter["new_free"] += not a["free"] and z["free"]
                counter["new_free_bg"] += not a["free"] and z["free"] and a["label"]=="no_return" and z["label"]=="background"
                counter["lost_free"] += a["free"] and not z["free"]
        summaries[split] = {k:v for k,v in s.items() if k!="cases"}
        summaries[split]["first_witness"] = dict(counter)
        summaries[split]["diagnostic_columns_by_screen_pad_hidden_shown"] = dict(edges)
        summaries[split]["near_far"] = [min(c["clips"][0] for c in s["cases"]),
                                        max(c["clips"][1] for c in s["cases"])]
    return summaries


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
