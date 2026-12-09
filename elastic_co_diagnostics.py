"""Post-hoc diagnostic: global train-only covariance and shuffled instance geometry."""

import json, time, pathlib, numpy as np, torch
from elastic_co_smoke import (
    CONFIG,
    Model,
    inputs,
    pack,
    instance,
    PAIRS,
    M,
    D,
    search,
)

ROOT = pathlib.Path(__file__).parent
torch.set_num_threads(CONFIG["cpu_threads"])
allr = []
result_files = []
for index, seed in enumerate(CONFIG["random_seeds"]):
    fn = (
        "elastic_co_results.json"
        if index == 0
        else f"elastic_co_results_seed{seed}.json"
    )
    result_files.append(fn)
    p = ROOT / fn
    base = json.loads(p.read_text())
    model = Model()
    model.load_state_dict(torch.load(str(p) + ".pt", weights_only=True))
    rng = np.random.default_rng(seed)
    train_data = pack(
        [
            inputs(
                *instance(rng, int(rng.choice([0, 2, 5, 10, 20]))),
                PAIRS[rng.choice(len(PAIRS), M, replace=False)],
            )
            for _ in range(CONFIG["training_instances_per_seed"])
        ]
    )
    original = model.precision
    with torch.no_grad():
        gs = []
        for inds in torch.arange(CONFIG["training_instances_per_seed"]).split(
            CONFIG["batch_size"]
        ):
            c, z, _ = model.encode(*[a[inds] for a in train_data])
            gs.append(original(c, z))
        allg = torch.cat(gs)
        global_cov = torch.linalg.inv(allg).mean(0)
        global_g = torch.linalg.inv(global_cov)
        variation = float(
            (allg - global_g).flatten(1).norm(dim=1).mean() / global_g.norm()
        )
    rng = np.random.default_rng(1000 + seed)
    cases = [instance(rng, 5) for _ in range(CONFIG["test_instances_per_seed"])]
    model.precision = lambda c, z: global_g.expand(len(c), D, D)
    glob = search(model, cases, "elastic")
    model.precision = lambda c, z: original(c, z).roll(1, 0)
    shuf = search(model, cases, "elastic")
    model.precision = original
    allr.append(
        dict(
            seed=seed,
            global_metric=glob,
            shuffled_metric=shuf,
            train_relative_metric_variation=variation,
        )
    )
    print(
        seed,
        "global",
        np.mean(glob["end"]),
        "shuffled",
        np.mean(shuf["end"]),
        "variation",
        variation,
        flush=True,
    )
(ROOT / "elastic_co_diagnostics.json").write_text(json.dumps(allr, indent=2))
for key in ["global_metric", "shuffled_metric"]:
    a = np.concatenate([r[key]["end"] for r in allr])
    b = np.concatenate(
        [
            json.loads((ROOT / f).read_text())["results"]["elastic"]["end"]
            for f in result_files
        ]
    )
    print(key, a.mean(), "paired gain of elastic", np.mean((a - b) / a) * 100)
