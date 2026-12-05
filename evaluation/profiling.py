from time import perf_counter

import numpy as np
import torch

from data.dataset import Dataset
from data.generate_pool import instance_pool
from models.model import ElasticCO
from search.evolution_strategy import solve
from training import joint_losses


def profile100(cfg, run, deadline):
    start = perf_counter()
    rows = [
        instance_pool(cfg["experiment"]["seed"], 100, "train", i, deadline)
        for i in range(4)
    ]
    ds = Dataset({k: np.stack([row[k] for row in rows]) for k in rows[0]})
    m = ElasticCO(cfg["model"])
    opt = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=0.0001)
    batch = next(ds.batches(42, 0, 4, True))
    t = perf_counter()
    rec, geo, metrics = joint_losses(m, batch)
    (rec + 0.1 * geo).backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    train_time = perf_counter() - t
    result = solve(
        ds.arrays["coords"][0],
        m,
        "full_geometry",
        instance=0,
        seed=42,
        candidate_budget=4,
    )
    run.json(
        "profile_tsp100",
        dict(
            complete_seconds=perf_counter() - start,
            training_batch_seconds=train_time,
            batch_size=4,
            metrics=metrics,
            search=result,
        ),
    )
