"""Stage 2 on-policy: fit Sigma_psi(c,z) = sigma^2[(1-gamma)I + gamma*shape] to proposals that the real
decode/repair/2-opt pipeline turns into new improving tours (cross-entropy-method style).

Usage: python train_onpolicy.py --config configs/onpolicy.yaml --checkpoint <run>/best_val.pt --out runs/onpolicy
The checkpoint supplies frozen I/E/D/normalizer (stage 1) and the dataset manifest."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from losses.geometry import onpolicy_nll
from models.model import ElasticCO
from search.onpolicy import collect, isotropic, learned
from train import load_datasets


def evaluate_ladder(model, data, op, seed):
    """Validation utility with CRN: isotropic over an extended sigma grid vs learned sigma (gamma=0) and shape."""
    args = (data["val"], range(op["val_instances"]), op["val_anchors"], op["proposals"], seed)
    result = {"iso": {}, "learned": {}}
    for sigma in op["sigma_grid"]:
        result["iso"][sigma] = collect(model, *args, isotropic(sigma), op["post_cap"])[0]
    for gamma in op["gamma_grid"]:
        result["learned"][gamma] = collect(model, *args, learned(gamma), op["post_cap"])[0]
    return result


def fit_metric(model, rows, op):
    params = list(model.M.parameters())
    opt = torch.optim.AdamW(params, lr=op["lr"], weight_decay=5e-5)
    n = len(rows["z"])
    model.M.train()
    for epoch in range(op["epochs_per_round"]):
        total = 0.0
        for idx in torch.randperm(n).split(op["batch_size"]):
            model.M.gamma.fill_(1.0)  # train the full shape; gamma is selected afterwards on validation
            cov = model.M.covariance(rows["context"][idx], rows["z"][idx])
            loss = onpolicy_nll(rows["delta"][idx], rows["weight"][idx], cov)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            total += float(loss) * len(idx)
        print(f"  epoch {epoch + 1}/{op['epochs_per_round']} nll={total / n:.5f}")
    model.M.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/onpolicy.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default="runs/onpolicy")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())  # own schema: read_config() rejects new keys
    op = cfg["onpolicy"]
    seed = cfg["experiment"]["seed"]
    torch.manual_seed(seed)
    torch.set_num_threads(cfg["experiment"]["num_threads"])
    stage1 = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    data = load_datasets(stage1["dataset_manifest"])
    model = ElasticCO(cfg["model"])
    state = {k: v for k, v in stage1["model"].items() if not k.startswith("M.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert all(k.startswith("M.") for k in missing) and not unexpected, (missing, unexpected)
    model.eval().requires_grad_(False)
    model.M.requires_grad_(True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_args = (data["train"], range(op["train_instances"]), op["anchors"], op["proposals"], seed + 1)
    history, best = [], None

    # Round 0: isotropic proposals at the best sigma of the extended grid (also the isotropic baseline).
    base = evaluate_ladder(model, data, op, seed + 7)["iso"]
    sigma_star = max(base, key=lambda s: base[s]["best4"])
    print("isotropic grid (best4):", {s: round(v["best4"], 6) for s, v in base.items()}, "-> sigma*", sigma_star)
    if sigma_star == max(op["sigma_grid"]):
        print("WARNING: isotropic optimum is at the edge of sigma_grid; extend it before trusting any comparison.")
    pooled = None
    sampler = isotropic(sigma_star)
    for rnd in range(op["rounds"]):
        stats, rows = collect(model, *train_args, sampler, op["post_cap"], keep_rows=True)
        rows = {k: v.clone() for k, v in rows.items()}  # leave inference mode so autograd can use them
        print(f"round {rnd}: collected {len(rows['z'])} anchors, {stats}")
        pooled = rows if pooled is None else {k: torch.cat((pooled[k], rows[k])) for k in rows}
        fit_metric(model, pooled, op)
        ladder = evaluate_ladder(model, data, op, seed + 7)
        gamma = max(ladder["learned"], key=lambda g: ladder["learned"][g]["best4"])
        score = ladder["learned"][gamma]["best4"]
        history.append(dict(round=rnd, train=stats, ladder=ladder, gamma=gamma))
        print(f"round {rnd}: best gamma={gamma} best4={score:.6f} vs iso* {base[sigma_star]['best4']:.6f}")
        if best is None or score > best:
            best = score
            model.M.gamma.fill_(gamma)
            torch.save(dict(model=model.state_dict(), config=cfg, stage="inference", gamma=gamma,
                            sigma_star=sigma_star, dataset_manifest=stage1["dataset_manifest"]), out / "best_val.pt")
        sampler = learned(1.0)  # later rounds sample from the current learned Sigma
    (out / "history.json").write_text(json.dumps(dict(isotropic=base, sigma_star=sigma_star, rounds=history),
                                                 indent=2, default=float))


if __name__ == "__main__":
    main()
