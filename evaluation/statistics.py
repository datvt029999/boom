import numpy as np


def paired_interval(rows,metric,base,full="full_geometry",*,ratio=False,seed=42):
    """Rows for one estimand. Match units first, average paired units within instance."""
    groups = {}
    for row in rows:
        if row["mode"] not in (base,full) or row[metric] is None:
            continue
        key = (row["instance"],row.get("seed"),row.get("anchor"))
        groups.setdefault(key,{})[row["mode"]] = row[metric]
    instances = {}
    for key,pair in groups.items():
        if base in pair and full in pair:
            instances.setdefault(key[0],[]).append((pair[full],pair[base]))
    if not instances:
        return dict(instances=0,pairs=0,estimate=None,low=None,high=None)
    values = np.array([np.mean(v,axis=0) for v in instances.values()])
    rng = np.random.default_rng(seed)
    sampled = values[rng.integers(len(values),size=(2000,len(values)))].mean(1)
    mean = values.mean(0)
    if ratio:
        if mean[0]<=0 or np.any(sampled[:,0]<=0):
            return dict(instances=len(values),pairs=sum(map(len,instances.values())),estimate=None,low=None,high=None)
        boot = sampled[:,1]/sampled[:,0]
        estimate = mean[1]/mean[0]
    else:
        boot = sampled[:,0]-sampled[:,1]
        estimate = mean[0]-mean[1]
    low,high = np.quantile(boot,[.025,.975])
    return dict(instances=len(values),pairs=sum(map(len,instances.values())),
                estimate=float(estimate),low=float(low),high=float(high))
