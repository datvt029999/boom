import torch

from data.generate_pool import neighbor_pool
from losses.geometry import build_target, shape_target


def oracle_target(model, h, d, parent, cost, z, d64, count, rng_factory, deadline):
    tours, nc, valid, _ = neighbor_pool(parent, d64, count, rng_factory, deadline)
    nb = torch.from_numpy(tours).long()[None]
    if not model.M.learn_scale:
        mask = torch.from_numpy(valid)[None]
        codes = z.new_zeros(1,count,model.latent_dim)
        if mask.any():
            packed = nb[:,mask[0]]
            codes[:,mask[0]] = model.normalize(torch.cat([model.encode_raw(h,d,t) for t in packed.split(16,1)],1))
        target,ok,stats = shape_target(z,codes,torch.tensor([cost],dtype=torch.float64),
                                      torch.from_numpy(nc)[None],mask)
        return (target[0] if ok.item() else None,
                dict(valid=int(mask.sum()),positive=int(stats["positive_count"].item()),raw_trace=stats["raw_trace"].item()))
    codes = torch.cat([model.encode_raw(h, d, part) for part in nb.split(16, 1)], 1)
    target, ok, stats = build_target(
        z[:, None],
        model.normalize(codes)[:, None],
        torch.tensor([[cost]], dtype=torch.float64),
        torch.from_numpy(nc)[None, None],
        torch.from_numpy(valid)[None, None],
    )
    return target[0, 0].float() if ok.item() else None, dict(
        valid=int(valid.sum()),
        positive=int((stats["rewards"] > 0).sum()),
        ess=float(stats["ess"].item()),
    )
