from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from robot_grasp.so101 import guarded_withdrawal as g
import argparse
import json,lzma

def main():
    p=argparse.ArgumentParser(description="Resume verified shards with a fresh interpreter per shard")
    p.add_argument("--split",choices=g.SIZES,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    split,out=a.split,a.out
    out.mkdir(exist_ok=True,parents=True)
    tasks=[]
    for shape in g.c.ARMS:
        (out/shape).mkdir(exist_ok=True,parents=True)
        for i in range(len(g.SIZES[split])):
            for j in range(0,len(g.SEEDS[split]),2):
                f=out/shape/f"{i}-{j:02}.json.xz"
                if f.exists():
                    try:
                        rows=json.loads(lzma.decompress(f.read_bytes()))
                        assert len(rows)==12
                        for row in rows:g.verify(row)
                        continue
                    except Exception as exc:
                        raise ValueError(f"Invalid existing shard {f}; move outside archive before resuming") from exc
                tasks.append((split,shape,i,j,out))
    print("Verified existing shards; remaining",len(tasks),flush=True)
    # Fresh interpreter per shard to bound renderer/scratch memory.
    with ProcessPoolExecutor(max_workers=a.workers,max_tasks_per_child=1) as pool:
        list(pool.map(g.shard,tasks))
    g.f.live.m.write(out/"summary.json",g.summarize(g.load(out,split)))
if __name__=="__main__":main()
