"""Post-hoc diagnostic for the frozen trained model; never selects a policy."""
import json
from pathlib import Path
import numpy as np
from robot_grasp.so101 import load_transient_risk as exp

ROOT=Path("experiments/load_transient_risk")


def report():
    model=exp.frozen_model(ROOT)
    rows=[r for p in sorted((ROOT/"dev").glob("*.xz")) for r in exp.read_archive(p)]
    s=json.loads((ROOT/"dev/summary.json").read_bytes())
    out={k:v for k,v in s.items() if k!="cases"}
    def range3(values):
        return [float(min(values)),float(np.median(values)),float(max(values))]
    out["risk_ranges_min_median_max"]={}
    for stream in exp.STREAMS:
        out["risk_ranges_min_median_max"][stream]={}
        for kind in ("bare","free","weak","strong"):
            group=[c for c in s["cases"] if (c["job"][-2]==0 if kind=="bare" else c["job"][-2]!=0 and c["job"][-1]==kind)]
            out["risk_ranges_min_median_max"][stream][kind]=range3([c["streams"][stream]["risk"] for c in group])
    old={}
    exact=0
    maxdif=[]
    fdist=[]
    onset=[]
    peak_times=[]
    window_diffs=[]
    for job,trace in rows:
        sig=exp.observed(exp.prefix(trace),"nominal",job[:5])
        key=tuple(job[:5])
        if job[-2]==0:
            old[key]=sig
        elif job[-1]=="strong":
            ref=old[key]
            exact+=np.array_equal(ref,sig)
            delta=np.abs(ref-sig)
            maxdif.append(np.max(delta,axis=0))
            peak_times.append(int(np.argmax(delta[:,0])))
            window_diffs.append([float(np.max(delta[a:b,0])) for a,b in ((0,90),(90,150),(150,400),(400,450),(450,467),(467,600),(600,750))])
            fdist.append(np.linalg.norm((exp.features(ref)-exp.features(sig))/np.array(model["scale"])))
            pad=trace[:,14]-trace[exp.bench.PRE-1,14]
            indices=np.where(pad>.0005)[0]
            if len(indices):
                onset.append(int(indices[0]))
    out["matched_bare_strong"]={"pairs":len(maxdif),"exact_quantized_signal":int(exact),
                               "median_peak_diff_N_includes_excluded_startup":np.median(maxdif,axis=0).tolist(),
                               "table_peak_time_ms_min_median_max":range3(peak_times),
                               "table_peak_window_N":{str(w):range3(np.array(window_diffs)[:,i]) for i,w in enumerate(((0,90),(90,150),(150,400),(400,450),(450,467),(467,600),(600,750)))},
                               "normalized_feature_L2_min_median_max":range3(fdist),
                               "first_pad_violation_ms_min_median_max":range3(onset)}
    # Extra diagnostic only: change sampling phase without changing model or thresholds.
    phase={}
    for ph in (0,5,10,15):
        ids=np.maximum(0,ph+(np.arange(exp.PREFIX)-ph)//20*20)
        right=wrong=0
        for job,trace in rows:
            sig=exp.observed(exp.prefix(trace),"nominal",job[:5])[ids]
            admit=exp.decide(sig,model)["veto"]
            right+=int(admit and job[-2]==0)
            wrong+=int(admit and job[-2]!=0)
        phase[str(ph)]={"correct":right,"wrong":wrong}
    out["exploratory_50hz_phase_ms"]=phase
    return out


if __name__=="__main__":
    print(json.dumps(report(),sort_keys=True,indent=2))
