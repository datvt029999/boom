"""Restore compatible v2 models and compute precision matrices on reference anchors."""

import torch

from model import Model
from utils.config import require
from utils.logger import progress


@torch.no_grad()
def anchor_matrices(model, data, c):
    """Return G_b for all initial anchors, [N,d,d]. Uses tour edges only and has no gradients."""
    matrices = []
    for x, y in progress(
        zip(data.coords.split(c.train.batch_size), data.tours.split(c.train.batch_size)),
        c,
        "Anchor precision",
        nested=True,
    ):
        p, ctx = model.instance_encoder(x)
        # z_b=sum_i e(y_i,y_i+1)/sqrt(n), reducing the tour-node axis [B,n,d] -> [B,d].
        z = model.tour_encoder.edges(p, ctx, y, y.roll(-1, 1)).sum(1) / y.size(1) ** 0.5
        matrices.append(model.metric(ctx, z))
    return torch.cat(matrices)


def restore(c, path):
    """Load a final v2 model with strict weight shapes and compatible architecture."""
    state = torch.load(path, map_location=c.experiment.device, weights_only=True)
    require(
        state.get("version") == 2 and state.get("stage") == "geometry",
        "Expected final v2 checkpoint",
    )
    old = state["config"]
    require(
        old["model"] == c.model.as_dict()
        and old["data"]["coord_dim"] == c.data.coord_dim
        and old["data"]["num_nodes"] == c.data.num_nodes
        and old["experiment"]["dtype"] == c.experiment.dtype,
        "Checkpoint model or data dimensions differ",
    )
    model = Model(c).to(c.experiment.device)
    weights = state["weights"]
    if "W" in weights:
        # v2 flat prototype keys; modules and operations have the same parameter shapes.
        prefixes = {
            "node": "instance_encoder.mlp",
            "edge": "tour_encoder.edge_mlp",
            "metric": "metric.mlp",
        }
        migrated = {}
        for key, tensor in weights.items():
            if key == "W":
                migrated["decoder.weight"] = tensor
            else:
                component, parameter = key.split(".", 1)
                migrated[f"{prefixes[component]}.{parameter}"] = tensor
        weights = migrated
    model.load_state_dict(weights)
    return model.eval().requires_grad_(False), state
