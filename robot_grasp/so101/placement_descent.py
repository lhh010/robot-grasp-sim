"""Original paired placement packets, and fixed half-speed placement contrast."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import lzma
from pathlib import Path

import numpy as np

from experiments.paired_bounds.stages import stage
from robot_grasp.so101 import paired_bounds as bounds, grip_transfer as t

ROOT = Path('experiments/placement_descent')
SIZES = {'dev': ((40,42),(52,54)), 'holdout': ((37,39),(45,47),(51,53),(57,59))}
SEEDS = {'dev': range(9061000,9061003), 'holdout': range(9060100,9060106)}
MODES = ('stock','early','early_slow')
FEATURES = ('closure','imbalance','low','bilateral_high','two_high')
DT_MS = 2


def delivered(trace, channel, planned, endpoint):
    """Return only packets usable strictly before the original endpoint."""
    keep,noise,gap = channel
    packets, carry, lift = [], [], []
    first_place = None
    for j,x in enumerate(trace):
        source = x[0]
        usable = source + 21
        if usable >= endpoint:
            break
        if not keep[j]:
            continue
        v = float(x[5] + gap[j])
        load = np.maximum(0., np.asarray(x[2:4])+noise[j]).tolist()
        if x[1]=='carry' and planned['carry']-100<source<=planned['carry']:
            carry.append((source,v))
        if x[1]=='lift' and planned['lift']-50<source<=planned['lift']:
            lift.append((source,v))
        if x[1]=='place':
            if first_place is None:
                first_place = usable
            packets.append(dict(source=source,usable=usable,force_N=load,opening_mm=v,
                                from_place_ms=DT_MS*(usable-planned['carry'])))
    # Constant latency guarantees every collected carry/lift reference predates placement.
    if first_place is not None:
        assert all(src+21 < first_place for src,_ in carry+lift)
    refs = carry if len(carry)>=2 else lift if len(lift)>=2 else []
    ref = float(np.median([v for _,v in refs])) if refs else None
    name = 'carry' if len(carry)>=2 else 'lift' if len(lift)>=2 else 'missing'
    return packets,ref,name,refs


def events(packets, ref):
    hit = dict.fromkeys(FEATURES)
    previous = None
    for p in packets:
        lo,hi=sorted(p['force_N'])
        high=hi>2
        vals=(ref is not None and ref-p['opening_mm']>=3,
              lo<=.035 and hi>=.15, hi<=.035, lo>2,
              high and previous is not None and p['source']-previous==10)
        for name,yes in zip(FEATURES,vals):
            if yes and hit[name] is None:
                hit[name]=p['usable']
        previous=p['source'] if high else None
    return hit


def timing(r,args):
    info=r['intervention']; planned=info['planned']; trace=r['telemetry']['trace']
    stop=info['abort']['step'] if info['abort'] else None
    endpoint=min(planned['place']+1,stop or planned['place']+1)
    if r['telemetry']['columns']!=list(t.d.c.COLS):
        raise ValueError('telemetry columns changed')
    # Reconstruct the actual original channel at the original source indices.
    channel=t.d.n.v.channel(args)
    # Replay the detector only to its first alarm; no future input is needed.
    detector=t.d.n.v.Detector(args,info['rule'])
    for i,x in enumerate(trace):
        detector.update(trace[:i+1],planned['lift'],planned['place'])
        if detector.first is not None: break
    stored=info['alarm']['first']
    if (None if stored is None else {k:v for k,v in stored.items() if k!='prefix'})!=detector.first:
        raise ValueError('original alarm replay mismatch')
    packets,ref,ref_kind,refs=delivered(trace,channel,planned,endpoint)
    reached=any(x[1]=='place' and x[0]<endpoint for x in trace)
    desk=next((x[0] for x in trace if x[1]=='place' and x[0]<endpoint and x[6]>.1),None)
    hits=events(packets,ref)
    results={}
    for k,v in hits.items():
        status=('no_place' if not reached else 'no_packets' if not packets else
                'missing_ref' if k=='closure' and ref is None else
                'no_hit' if v is None else 'late' if 2*(endpoint-v)<60 else 'timely')
        results[k]=dict(status=status,from_place_ms=None if v is None else 2*(v-planned['carry']),
                        lead_ms=None if v is None else 2*(endpoint-v))
    return dict(stage='success' if r['success'] else stage(r),strict=bounds.strict(r),
                endpoint_from_place_ms=2*(endpoint-planned['carry']),
                reference=ref_kind,ref_mm=ref,reference_sources=refs,packets=len(packets),
                first_packet_ms=packets[0]['from_place_ms'] if packets else None,
                last_packet_ms=packets[-1]['from_place_ms'] if packets else None,
                desk_from_place_ms=None if desk is None else 2*(desk-planned['carry']),
                desk_lead_ms=None if desk is None else 2*(endpoint-desk),events=results)


def historical():
    cases=[]; seen=set()
    for version,folder in bounds.SOURCES.items():
        root=Path('experiments')/folder/'holdout'
        rows=json.loads((root/'summary.json').read_bytes())['cases']
        for i,x in enumerate(rows):
            if 'stock' not in x or 'early' not in x or x['args'][1]!='box' or x['args'][-1]!=145:
                continue
            row=json.loads(lzma.decompress((root/f'{i:03}.xz').read_bytes()))
            args=row['args']
            if args!=x['args'] or tuple(args) in seen: raise ValueError('historical pairing')
            seen.add(tuple(args))
            a,b=[row['results'][m]['values'][t.e.KEY][0] for m in ('stock','early')]
            for m,r in zip(('stock','early'),(a,b)):
                if any(x[m][k]!=r[k] for k in ('success','collision','peak','released')):
                    raise ValueError('historical outcome mismatch')
            group='stock_success' if a['success'] else 'early_rescue' if b['success'] else 'both_failed'
            cases.append(dict(args=args,version=version,pair_group=group,
                              lanes={m:timing(r,args) for m,r in zip(('stock','early'),(a,b))}))
    grouped={}
    for m in ('stock','early'):
        grouped[m]={}
        for g in sorted({(x['pair_group'],x['lanes'][m]['stage']) for x in cases}):
            v=[x['lanes'][m] for x in cases if (x['pair_group'],x['lanes'][m]['stage'])==g]
            grouped[m]['/'.join(g)]=dict(n=len(v),events={k:Counter(z['events'][k]['status'] for z in v) for k in FEATURES},
                          desk_timely=sum(z['desk_lead_ms'] is not None and z['desk_lead_ms']>=60 for z in v))
    return dict(n=len(cases),grouped=grouped,cases=cases)


def slow_path(path):
    """Exactly the same piecewise-linear curve, twice as many steps."""
    out=np.empty((2*len(path)-1,path.shape[1]),dtype=path.dtype)
    out[::2]=path
    out[1::2]=(path[:-1]+path[1:])*.5
    return out


class Trial(t.Trial):
    def measure_grip(self,obs,paths,mode):
        self.place_digest=hashlib.sha256()
        original=dict(paths)
        if mode=='early_slow':
            paths=[(phase,slow_path(path) if phase=='place' else path) for phase,path in paths]
        for phase,path in paths:
            if mode=='early_slow' and phase=='place':
                assert np.array_equal(path[::2],original[phase])
            else:
                assert np.array_equal(path,original[phase])
        r=super().measure_grip(obs,paths,'early' if mode=='early_slow' else mode)
        r['pre_place_prefix']=self.place_digest.hexdigest()
        return r

    def contact_sample(self,phase):
        r=super().contact_sample(phase)
        if phase in ('approach','lower','close','lift','carry'):
            self.place_digest.update(bytes.fromhex(t.f.p.pick.support.state_digest(self.d.qpos,self.d.qvel,self.d.ctrl)))
        return r


def jobs(split):
    return [(split,s,w,h,k,m) for s in t.d.c.ARMS for w,h in SIZES[split] for k in SEEDS[split] for m in t.d.MASSES]


def simulate(args):
    # Same perception, initial state and gates as alpha.42; all three physical runs.
    _,shape,w,h,seed,mass=args
    item=t.f.vision.Fixture('stop_0',shape,(w,w,h))
    model,data=t.f.live.begin(item,t.e.KEY)
    body=model.geom_bodyid[model.geom('shape').id]
    model.body_inertia[body]*=mass/90
    model.body_mass[body]=mass/1000
    t.d.mj.mj_setConst(model,data)
    with t.d.mj.Renderer(model,height=t.f.vision.PIXELS,width=t.f.vision.PIXELS) as rr:
        obs,exp,_=t.f.live.observe(item,seed,0,'clean',model,data,rr)
    frames,_=t.f.a.frames_of(obs,exp,'clean',0)
    _,old=t.f.a.observe_plan(frames)
    plan,reason=t.f.fresh(old,frames[old['frame']])
    accepted=reason=='complete' and plan['frame']==0
    dec=dict(status='candidate' if accepted else 'reject',reason=reason,frame=old['frame'],candidate=plan['candidate'] if accepted else None)
    row=dict(args=args,decision=dec,frames=[t.f.a.encode(x) for x in frames],results={})
    if not accepted: return row
    obs.update(candidate=dec['candidate'],observation=t.f.vision.propose(plan['image']),depth_sha256=t.f.a.sha(plan['image']))
    for mode in MODES:
        arm=Trial('so101',item)
        arm.models=t.f.s.frozen(); arm.args=tuple(args[1:]); arm.scene_args=args
        arm.rule=t.d.g.RULE; arm.loss_channel='mixed'
        row['results'][mode]=t.f.p.run_arm(arm,obs,physics={t.e.KEY:(mass/1000,1.)},grips=(mode,))
    return row


def case(row,args):
    x=t.pair(row,tuple(args))
    if not row['results']: return x
    ars=row['results']; a,b,c=(ars[m] for m in MODES)
    if len({r['status'] for r in ars.values()})!=1 or len({r['path_hash'] for r in ars.values()})!=1:
        raise ValueError('gate or original route differs')
    if 'early' not in x: return x
    old,new=(r['values'][t.e.KEY][0] for r in (b,c))
    p,q=old['intervention']['planned'],new['intervention']['planned']
    delta=p['place']-p['carry']
    if delta!=575 or any(q[k]-p[k]!=(delta if k in ('place','release','retreat') else 0) for k in p):
        raise ValueError('unexpected duration')
    if old['pre_place_prefix']!=new['pre_place_prefix'] or old['before']!=new['before']:
        raise ValueError('changed pre-place prefix')
    if [z for z in old['telemetry']['trace'] if z[0]<=p['carry']]!=[z for z in new['telemetry']['trace'] if z[0]<=p['carry']]:
        raise ValueError('changed pre-place telemetry')
    # An earlier lift stop removes the place stage altogether. Actual time must then match.
    if old['stop']!=new['stop'] or new['steps']-old['steps']!=delta*int(not old['stop']):
        raise ValueError('unexpected execution horizon')
    for m,run in zip(MODES,(a['values'][t.e.KEY][0],old,new)):
        x[m]=dict(success=run['success'],strict=bounds.strict(run),collision=run['collision'],peak=run['peak'],
                  high=bounds.high(run),released=run['released'],alarm=run['intervention']['abort'] is not None,
                  stage='success' if run['success'] else stage(run),steps=run['steps'],
                  withdrawal=run['withdrawal']['status'],stop=run['stop'])
    return x


def summarize(rows,split):
    cases=[case(row,a) for row,a in zip(rows,jobs(split),strict=True)]
    pairs=[x for x in cases if 'early_slow' in x]
    def report(part):
        out=dict(n=len(part),totals={},contrasts={})
        for m in MODES:
            z=[x[m] for x in part]
            out['totals'][m]=dict(**{k:sum(r[k] for r in z) for k in ('success','strict','collision','high','released','alarm')},
              peak_max=max((r['peak'] for r in z),default=None),seconds=sum(r['steps'] for r in z)*.002,stages=Counter(r['stage'] for r in z))
        for m in ('stock','early'):
            out['contrasts'][m]={k:dict(added=sum(x['early_slow'][k] and not x[m][k] for x in part),
                                         removed=sum(x[m][k] and not x['early_slow'][k] for x in part))
                                      for k in ('success','strict','collision','high','released','alarm')}
        return out
    return dict(n=len(cases),paired=len(pairs),actual=len(pairs)*3,status=Counter(x['status'] for x in cases),
                total=report(pairs),groups={f'{s}_{m}':report([x for x in pairs if x['args'][1]==s and x['args'][-1]==m])
                    for s in t.d.c.ARMS for m in t.d.MASSES},cases=cases)


def collect(task):
    path,args=task
    rows=[]
    for a in args:
        row=simulate(a); case(row,a); rows.append(row)
    tmp=path.with_suffix('.tmp')
    tmp.write_bytes(lzma.compress(t.d.c.canonical(rows),preset=3)); tmp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',choices=('history',*SIZES),required=True)
    p.add_argument('--out',type=Path,required=True); p.add_argument('--read',type=Path)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.split=='history':
        report=historical()
    else:
        expected=jobs(a.split); root=a.read or a.out
        tasks=[(root/f'{i//4:03}.xz',expected[i:i+4]) for i in range(0,len(expected),4)]
        if not a.read:
            with ProcessPoolExecutor(a.workers) as pool: list(pool.map(collect,tasks))
        rows=[row for path,_ in tasks for row in json.loads(lzma.decompress(path.read_bytes()))]
        report=summarize(rows,a.split)
    t.f.live.m.write(a.out/'summary.json',report)


if __name__=='__main__': main()
