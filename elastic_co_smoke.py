"""TSP100 CPU smoke test. Two objectives, no objective predictor. Requires numpy, torch."""

import argparse, json, pathlib, time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).parent
CONFIG = json.loads((ROOT / "elastic_co_config.json").read_text())
N = CONFIG["problem_size"]
D = CONFIG["latent_dimension"]
M = CONFIG["candidate_move_pool"]
P = CONFIG["geometry_probes"]
HIDDEN = CONFIG["hidden_dimension"]
RANK = CONFIG["metric_rank"]
BATCH_SIZE = CONFIG["batch_size"]
SEARCH_ITERATIONS = CONFIG["search_iterations"]
PROPOSALS = CONFIG["proposals_per_iteration"]
PAIRS = np.array(
    [(i, j) for i in range(N) for j in range(i + 2, N) if (i, j) != (0, N - 1)]
)


def move(y, i, j):
    z = y.copy()
    z[i + 1 : j + 1] = z[i + 1 : j + 1][::-1]
    return z


def cost(x, y):
    return float(np.linalg.norm(x[y] - x[np.roll(y, -1)], axis=-1).sum())


def instance(rng, k):
    if CONFIG["coordinate_distribution"] != "uniform":
        raise ValueError(CONFIG["coordinate_distribution"])
    x = rng.uniform(
        CONFIG["coordinate_min"], CONFIG["coordinate_max"], size=(N, 2)
    ).astype("float32")
    d = np.linalg.norm(x[:, None] - x[None, :], axis=-1)
    y = [0]
    for _ in range(N - 1):
        row = d[y[-1]].copy()
        row[y] = np.inf
        y.append(int(row.argmin()))
    y = np.array(y)
    for i, j in PAIRS[rng.integers(len(PAIRS), size=k)]:
        y = move(y, i, j)
    return x, y


def inputs(x, y, pairs, labels=False):
    xc = x - x.mean(0)
    a = y[pairs[:, 0]]
    b = y[(pairs[:, 0] + 1) % N]
    c = y[pairs[:, 1]]
    d = y[(pairs[:, 1] + 1) % N]

    def edge(u, v):
        q, r = xc[u], xc[v]
        v = q - r
        return np.concatenate(
            [(q + r) / 2, np.abs(v), np.linalg.norm(v, axis=-1, keepdims=True)], -1
        )

    old = edge(y, np.roll(y, -1))
    f = np.stack([edge(a, c), edge(b, d), edge(a, b), edge(c, d)], -2)
    if labels:
        return xc, old, f, f[:, 0, 4] + f[:, 1, 4] - f[:, 2, 4] - f[:, 3, 4]
    return xc, old, f


def pack(rows):
    return [torch.tensor(np.stack(a), dtype=torch.float32) for a in zip(*rows)]


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.node = nn.Sequential(
            nn.Linear(2, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, HIDDEN // 2)
        )
        self.edge = nn.Sequential(
            nn.Linear(5 + HIDDEN, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, D)
        )
        self.adapter = nn.Linear(D, D, bias=False)
        nn.init.eye_(self.adapter.weight)
        self.metric = nn.Sequential(
            nn.Linear(HIDDEN + D, HIDDEN),
            nn.SiLU(),
            nn.Linear(HIDDEN, HIDDEN),
            nn.SiLU(),
            nn.Linear(HIDDEN, (1 + RANK) * D),
        )
        with torch.no_grad():
            self.metric[-1].weight.mul_(0.05)
            self.metric[-1].bias.zero_()
            self.metric[-1].bias[:D] = np.log(0.75 / 3)

    def encode(self, x, old, f):
        h = self.node(x)
        c = torch.cat([h.mean(1), h.amax(1)], -1)

        def emb(a):
            cc = c.reshape((len(c),) + (1,) * (a.ndim - 2) + (HIDDEN,)).expand(
                *a.shape[:-1], HIDDEN
            )
            return self.edge(torch.cat([a, cc], -1))

        z = emb(old).sum(1) / np.sqrt(N)
        ef = emb(f)
        diff = ef[:, :, 0] + ef[:, :, 1] - ef[:, :, 2] - ef[:, :, 3]
        return c, z, F.normalize(diff, dim=-1, eps=1e-6)

    def logits(self, eps, dirs):
        return 2.5 * torch.einsum("bpd,bmd->bpm", self.adapter(eps), dirs)

    def precision(self, c, z):
        raw = self.metric(torch.cat([c, z], -1))
        diag = 0.25 + 3.75 * raw[:, :D].sigmoid()
        u = raw[:, D:].reshape(-1, D, RANK)
        u = 2 * u / (1 + u.square().sum((1, 2), keepdim=True).clamp_min(1e-12).sqrt())
        return torch.diag_embed(diag) + u @ u.transpose(-1, -2)


def train(model, data):
    opt = torch.optim.Adam(
        list(model.node.parameters())
        + list(model.edge.parameters())
        + list(model.adapter.parameters()),
        lr=CONFIG["training_learning_rate"],
    )
    optg = torch.optim.Adam(
        model.metric.parameters(), lr=CONFIG["training_learning_rate"]
    )
    hist = []
    for epoch in range(16):
        losses = []
        acc = []
        for ix in torch.randperm(len(data[0])).split(BATCH_SIZE):
            x, old, f, dc = [a[ix] for a in data]
            if epoch < 6:
                c, z, dirs = model.encode(x, old, f)
                labels = torch.arange(M).expand(len(ix), M)
                logits = model.logits(dirs + torch.randn_like(dirs) * 0.15, dirs)
                loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
                opt.zero_grad()
                loss.backward()
                opt.step()
                acc.append(float((logits.argmax(-1) == labels).float().mean()))
            else:
                with torch.no_grad():
                    c, z, dirs = model.encode(x, old, f)
                    eps = torch.randn(len(ix), P, D)
                    probs = model.logits(eps, dirs).softmax(-1)
                    utility = torch.exp(
                        (-dc / CONFIG["utility_temperature"]).clamp(-3, 3)
                    )
                    w = (probs * utility[:, None, :]).sum(-1)
                    w = w / w.sum(-1, keepdim=True)
                    target = (1 - CONFIG["covariance_shrinkage"]) * torch.einsum(
                        "bp,bpi,bpj->bij", w, eps, eps
                    ) + CONFIG["covariance_shrinkage"] * torch.eye(D)
                g = model.precision(c, z)
                loss = (
                    0.5
                    * (
                        (g * target).sum((-1, -2)) - torch.linalg.slogdet(g).logabsdet
                    ).mean()
                    / D
                )
                optg.zero_grad()
                loss.backward()
                optg.step()
            losses.append(float(loss.detach()))
        hist.append(
            dict(
                epoch=epoch + 1,
                phase="chart" if epoch < 6 else "metric",
                loss=float(np.mean(losses)),
                accuracy=float(np.mean(acc)) if acc else None,
            )
        )
        print(hist[-1], flush=True)
    return hist


def search(model, cases, mode, adapt=False, steps=SEARCH_ITERATIONS, k=PROPOSALS):
    b = len(cases)
    xs = [x for x, y in cases]
    ys = [y.copy() for x, y in cases]
    start = np.array([cost(x, y) for x, y in cases])
    current = start.copy()
    curves = [start.copy()]
    cond = []
    scale = []
    rng = np.random.default_rng(2027)
    tg = torch.Generator().manual_seed(2027)
    A = (
        model.adapter.weight.detach()
        .clone()
        .expand(b, D, D)
        .clone()
        .requires_grad_(adapt)
    )
    opt = (
        torch.optim.SGD([A], lr=CONFIG["decoder_adaptation_learning_rate"])
        if adapt
        else None
    )
    for t in range(steps):
        pools = [PAIRS[rng.choice(len(PAIRS), M, replace=False)] for _ in cases]
        inp = pack([inputs(x, y, pool) for x, y, pool in zip(xs, ys, pools)])
        with torch.no_grad():
            c, z, dirs = model.encode(*inp)
            g = model.precision(c, z)
            cov = torch.linalg.inv(g)
            tr = cov.diagonal(dim1=-2, dim2=-1).mean(-1)
            cond.append(torch.linalg.cond(g).numpy())
            scale.append(tr.numpy())
            noise = torch.randn(b, k, D, generator=tg)
            u = torch.rand(b, k, 1, generator=tg)
            if mode == "iso":
                eps = noise
            elif mode == "scale":
                eps = noise * tr[:, None, None].sqrt()
            elif mode == "shape":
                eps = noise @ torch.linalg.cholesky(cov / tr[:, None, None]).transpose(
                    -1, -2
                )
            elif mode == "elastic":
                eps = noise @ torch.linalg.cholesky(cov).transpose(-1, -2)
            elif mode == "random":
                eps = noise
            else:
                raise ValueError(mode)
        with torch.set_grad_enabled(adapt):
            lp = (
                2.5 * (eps @ A.transpose(-1, -2)) @ dirs.transpose(-1, -2)
            ).log_softmax(-1)
        actions = (
            (lp.detach().exp().cumsum(-1) < u).sum(-1).clamp_max(M - 1).numpy()
            if mode != "random"
            else (u.squeeze(-1) * M).long().numpy()
        )
        costs = np.empty((b, k), dtype=np.float32)
        for i in range(b):
            cand = [move(ys[i], *pools[i][a]) for a in actions[i]]
            assert all(len(set(y)) == N for y in cand)
            costs[i] = [cost(xs[i], y) for y in cand]
            j = costs[i].argmin()
            if costs[i, j] < current[i] - 1e-7:
                current[i] = costs[i, j]
                ys[i] = cand[j]
        if adapt:
            ct = torch.tensor(costs)
            adv = ct - (ct.sum(-1, keepdim=True) - ct) / (k - 1)
            loss = (
                (adv * lp.gather(-1, torch.tensor(actions)[..., None]).squeeze(-1))
                .mean(-1)
                .sum()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        curves.append(current.copy())
    return dict(
        start=start.tolist(),
        end=current.tolist(),
        curves=np.array(curves).T.tolist(),
        condition=np.array(cond).mean(0).tolist(),
        scale=np.array(scale).mean(0).tolist(),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="elastic_co_results.json")
    p.add_argument("--train", type=int, default=CONFIG["training_instances_per_seed"])
    p.add_argument("--test", type=int, default=CONFIG["test_instances_per_seed"])
    p.add_argument("--seed", type=int, default=CONFIG["random_seeds"][0])
    args = p.parse_args()
    torch.set_num_threads(CONFIG["cpu_threads"])
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = Model()
    t = time.perf_counter()
    data = pack(
        [
            inputs(
                *instance(rng, int(rng.choice([0, 2, 5, 10, 20]))),
                PAIRS[rng.choice(len(PAIRS), M, replace=False)],
                True
            )
            for _ in range(args.train)
        ]
    )
    hist = train(model, data)
    train_s = time.perf_counter() - t
    rng = np.random.default_rng(1000 + args.seed)
    cases = [instance(rng, 5) for _ in range(args.test)]
    results = {}
    times = {}
    for mode, adapt in [
        ("random", False),
        ("iso", False),
        ("scale", False),
        ("shape", False),
        ("elastic", False),
        ("iso", True),
        ("elastic", True),
    ]:
        key = mode + ("_adapt" if adapt else "")
        t = time.perf_counter()
        results[key] = search(model, cases, mode, adapt)
        times[key] = time.perf_counter() - t
        print(key, np.mean(results[key]["end"]), times[key], flush=True)
    output = dict(
        config=vars(args),
        params=sum(p.numel() for p in model.parameters()),
        train_s=train_s,
        hist=hist,
        results=results,
        times=times,
    )
    open(args.out, "w").write(json.dumps(output, indent=2))
    torch.save(model.state_dict(), args.out + ".pt")


if __name__ == "__main__":
    main()
