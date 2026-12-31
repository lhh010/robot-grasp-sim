"""Rebuild the early load screening figure and paired review from the frozen holdout."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
STREAMS = {"nominal":"主流", "stress":"双倍噪声", "drift":"独立漂移", "shared_drift":"同向漂移"}
MODES = {"joint":"关节", "pads":"指尖", "fusion":"融合"}


def paired(cases, stream):
    tally = {}
    for mass in (135,155):
        counts = [0,0,0,0]
        for case in cases:
            if case["args"][-2] != mass:
                continue
            row = case[stream]["240"]
            joint, fusion = (int(bool(row[k]) and row[k]["upper"]<.145) for k in ("joint","fusion"))
            counts[2*joint+fusion] += 1
        tally[mass] = dict(neither=counts[0], only_fusion=counts[1], only_joint=counts[2], both=counts[3])
    return tally


def render(summary):
    n = summary["n"]//2
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="684" viewBox="0 0 1060 684" role="img">',
           '<title>SO-101 负载筛选，轻物覆盖与重物误判</title>',
           '<rect width="1060" height="684" rx="16" fill="#f3f7fa"/>',
           '<g font-family="Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif">']

    def label(x,y,s,size=18,color="#14334a",weight=400):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}">{s}</text>')

    label(32,48,"SO-101    抬升 240 ms 后，哪些物品可以判轻？",28,weight=700)
    label(32,87,f"独立留出各 {n} 件轻物和重物。固定 0.95 N 实际执行，三种筛选只做离线判断。")
    label(240,135,"正确识别的轻物",weight=600)
    label(738,135,"重判轻",weight=600)
    label(873,135,"总弃权",weight=600)
    for i,(stream,title) in enumerate(STREAMS.items()):
        y = 172+116*i
        label(32,y+33,title,weight=600)
        for k,(mode,name) in enumerate(MODES.items()):
            z = summary["totals"][stream]["240"][mode]
            t = y+32*k
            color = ["#587595","#88a3b6","#04786e"][k]
            label(162,t,name,17,color,600)
            out.append(f'<rect x="240" y="{t-16}" width="380" height="18" fill="#dde7ee"/>')
            out.append(f'<rect x="240" y="{t-16}" width="{380*z["light"]/n:.2f}" height="18" fill="{color}"/>')
            label(636,t,z["light"],19,color,600)
            label(751,t,z["heavy_as_light"],19,"#b04427" if z["heavy_as_light"] else "#14334a",600)
            label(894,t,z["missing"])
    label(32,648,"两路漂移同时低估重量时，应重点检查重判轻。弃权包含两种质量下无法判断的初态。",17)
    return "\n".join(out+["</g></svg>",""])


if __name__ == "__main__":
    summary = json.loads((ROOT/"holdout/summary.json").read_bytes())
    data = {s:paired(summary["cases"],s) for s in STREAMS}
    (ROOT/"paired.json").write_text(json.dumps(data,indent=2)+"\n",newline="\n")
    (ROOT/"screening.svg").write_text(render(summary),encoding="utf8",newline="\n")
