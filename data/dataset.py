from time import perf_counter

import numpy as np
import torch
from tqdm import tqdm

from artifacts import file_hash
from data.generate_pool import instance_pool
from problems.tsp.adapter import features


def generate(cfg, run, deadline):
    """Persist independent train/validation pools, raw objective statistics and byte fingerprints under the shared deadline."""
    seed, n = cfg["experiment"]["seed"], cfg["problem"]["size"]
    manifest = dict(
        seed=seed,
        size=n,
        stream_keys="[seed,N,split_id,instance,stage,anchor,slot]",
        split_ids={"train": 11, "val": 22, "test": 33},
        splits={},
    )
    result = {}
    for split in ("train", "val"):
        count = cfg["data"][split + "_instances"]
        rows = []
        started = perf_counter()
        try:
            for i in tqdm(range(count), desc=f"Generate {split}", unit="instance", disable=None):
                t = perf_counter()
                rows.append(instance_pool(seed, n, split, i, deadline,
                            smoke=cfg["training"].get("protocol") == "two_stage"))
                run.log(
                    "pool_generation",
                    dict(split=split, instance=i, elapsed_s=perf_counter() - t),
                )
        except (TimeoutError, KeyboardInterrupt):
            partial = None
            if rows:
                partial = run.file(split + "_partial_pool", "npz")
                np.savez_compressed(
                    partial, **{k: np.stack([r[k] for r in rows]) for k in rows[0]}
                )
            manifest["partial_split"] = dict(
                split=split,
                complete_instances=len(rows),
                requested=count,
                partial_cache=str(partial) if partial else None,
                elapsed_s=perf_counter() - started,
            )
            run.json("dataset_manifest", manifest)
            raise
        arrays = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
        path = run.file(split + "_pool", "npz")
        np.savez_compressed(path, **arrays)
        valid = arrays["neighbor_valid"]
        gain = arrays["anchor_cost"][..., None] - arrays["neighbor_cost"]
        rewards = np.where(
            valid & (gain > 1e-10), gain / arrays["anchor_cost"][..., None], 0
        )
        den = np.maximum(rewards.sum(-1, keepdims=True), 1e-30)
        ess = 1 / np.maximum(np.square(rewards / den).sum(-1), 1e-30)
        pos = rewards.sum(-1) > 0
        manifest["splits"][split] = dict(
            count=count,
            sha256=file_hash(path),
            path=str(path),
            seconds=perf_counter() - started,
            invalid_fraction=float(1 - valid.mean()),
            duplicate_anchor_slots=sum(
                len(a) - len(set(map(tuple, a))) for a in arrays["anchors"]
            ),
            coverage_by_anchor_slot=pos.mean(0).tolist(),
            attempts_by_operator=arrays["neighbor_attempts"].reshape(count,-1,4,4).sum((0,1,3)).tolist(),
            valid_neighbors=int(valid.sum()), positive_neighbors=int((rewards>0).sum()),
            duplicate_attempts=int(arrays["neighbor_attempts"].sum()-valid.sum()),
            mean_cost_by_slot=arrays["anchor_cost"].mean(0).tolist(),
            certified_by_slot=arrays["anchor_local_opt"].mean(0).tolist(),
            positive_by_operator=[
                float((rewards[:, :, i : i + 4] > 0).mean()) for i in range(0, 16, 4)
            ],
            reward_quantiles=np.quantile(rewards[valid], [0, 0.5, 0.9, 1]).tolist(),
            mean_positive_ess=float(ess[pos].mean()) if pos.any() else None,
        )
        run.json("dataset_manifest", manifest)
        result[split] = Dataset(arrays)
    if {a.tobytes() for a in result["train"].arrays["coords"]} & {
        a.tobytes() for a in result["val"].arrays["coords"]
    }:
        raise ValueError("coordinate split collision")
    return result, manifest


class Dataset:
    def __init__(self, arrays):
        self.arrays = arrays
        self.x, self.d = features(arrays["coords"])

    def __len__(self):
        return len(self.x)

    def batches(self, seed, epoch, batch_size, training):
        """Yield features [B,N,F], reconstruction tours [B,A,R,N], teacher neighbors [B,A,K,N] and aligned masks/costs. Last B may be partial."""
        n = len(self)
        base = [seed, 911 if training else 912]
        epoch = epoch if training else 0
        anchors = self.arrays["anchors"].shape[1]
        cycle, offset = divmod(epoch, anchors // 2)
        order = (
            np.random.default_rng(base + [epoch, 0]).permutation(n)
            if training
            else np.arange(n)
        )
        schedule = (
            np.random.default_rng(base + [cycle, 1]).random((n, anchors)).argsort(axis=1)
        )
        for start in range(0, n, batch_size):
            ids = order[start : start + batch_size]
            slots = schedule[ids, 2 * offset : 2 * offset + 2]
            take = (ids[:, None], slots)
            a = self.arrays
            anchors, neighbors, valid = (
                a[k][take] for k in ("anchors", "neighbors", "neighbor_valid")
            )
            rng = np.random.default_rng(base + [epoch, start, 2])
            # Uniform argmax of iid uniforms restricted to valid neighbors.
            idx = np.where(valid, rng.random(valid.shape), -1.0).argmax(-1)
            picked = np.take_along_axis(neighbors, idx[..., None, None], axis=2)[
                :, :, 0
            ]
            rec = np.stack(
                (anchors, np.where(valid.any(-1)[..., None], picked, anchors)), 2
            )
            rec_ok = np.stack((np.ones_like(idx, bool), valid.any(-1)), 2)
            yield dict(
                x=self.x[ids],
                d=self.d[ids],
                rec=torch.from_numpy(rec).long(),
                rec_ok=torch.from_numpy(rec_ok),
                nb=torch.from_numpy(neighbors).long(),
                valid=torch.from_numpy(valid),
                cost=torch.from_numpy(a["anchor_cost"][take]),
                neighbor_cost=torch.from_numpy(a["neighbor_cost"][take]),
            )
