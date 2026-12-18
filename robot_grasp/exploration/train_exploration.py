"""Two-stage fitted Q iteration from matched contact rollouts."""
from robot_grasp.paths import DATA_DIR
import json
import numpy as np

from robot_grasp.exploration.collect_exploration import DATA,SEEDS
from robot_grasp.exploration.exploration import MODEL, PLANS, feedback


def reward(s,cost):
    # Pay for time spent sensing; don't reward a premature abort for being fast.
    return (float(s["reason"]=="pass")-1.5*(s["reason"] in ("damage","contact"))
            -cost*s["seconds"]-.15*max(0,s["peak"]-.70))


def ridge(x,y,lam):
    penalty = np.eye(x.shape[1])*lam
    penalty[0,0] = .01
    return np.linalg.solve(x.T@x+penalty,x.T@y)


def train(rows,cost):
    x = np.array([r["context"] for r in rows])
    y = np.array([[reward(a,cost) for a in r["results"]] for r in rows])
    first,again = [],[]
    for i in (1,2):
        good = [j for j,r in enumerate(rows) if r["results"][i]["first"]["result"]=="ok"]
        z = np.array([feedback(x[j],rows[j]["results"][i]["first"]) for j in good])
        gain = y[good,i+2]-y[good,i]
        w = ridge(z,gain,2.)
        again.append(w)
        # Reward useful early information with a proper probability score.
        # For both continuations the first observation is identical.
        value = y[:,i].copy()
        for j,obs in zip(good,z):
            result = rows[j]["results"][i]
            label = float(result["reason"]=="damage")
            before = x[j,6]/3
            after = result["first"]["estimate"]["damage"]
            value[j] += 2*((before-label)**2-(after-label)**2)
            value[j] += max(0.,float(obs@w))
        first.append(ridge(x,value-y[:,0],1.5))
    return dict(first=np.column_stack([np.zeros(x.shape[1]),*first]),again=np.column_stack(again))


if __name__=="__main__":
    rows = json.loads(DATA.read_text(encoding="utf8"))
    if {r["seed"] for r in rows}!=set(SEEDS):
        raise ValueError("Complete the matched schedule collection first")
    for r in rows:
        assert [tuple(a["plan"]) for a in r["results"]]==list(PLANS)
    trials = []
    for cost in (.075,.10,.125,.14,.16,.18,.20,.22):
        w = train(rows,cost)
        chosen = []
        for row in rows:
            x = row["context"]
            i = int(np.argmax(x@w["first"]))
            if i:
                t = row["results"][i]["first"]
                if t["result"]=="ok" and feedback(x,t)@w["again"][:,i-1]>0:
                    i += 2
            chosen.append(row["results"][i])
        trials.append(dict(cost=cost,damage=sum(s["reason"]=="damage" for s in chosen),
                           success=sum(s["reason"]=="pass" for s in chosen),
                           seconds=sum(s["seconds"] for s in chosen)))
    best = min(trials,key=lambda t:(t["damage"],-t["success"],t["seconds"]))
    print("Training replay",best)
    (DATA_DIR / "exploration_training.json").write_text(json.dumps(dict(best=best,trials=trials),indent=2)+"\n")
    weights = train(rows,best["cost"])
    np.savez(MODEL,**weights)
    for i,plan in enumerate(PLANS):
        steps = [r["results"][i] for r in rows]
        print(plan,len(steps),sum(s["reason"]=="pass" for s in steps),
              sum(s["reason"]=="damage" for s in steps))
