"""Instance and tour encoders, bounded precision field, local decoder and complete chart model."""

import math

import torch
from torch import nn

from problem import endpoints


class InstanceEncoder(nn.Module):
    """Encode the centered node coordinates and pool a permutation-invariant context."""

    def __init__(self, c):
        """Construct the coordinate-to-node embedding MLP."""
        super().__init__()
        m = c.model
        self.mlp = nn.Sequential(
            nn.Linear(c.data.coord_dim, m.node_hidden_dim),
            nn.SiLU(),
            nn.Linear(m.node_hidden_dim, m.node_output_dim),
        )

    def forward(self, x):
        """Center x [B,n,2] and pool node MLP activations into c=[mean h,max h] [B,2h], differentiable."""
        p = x - x.mean(1, keepdim=True)  # Subtract each instance's own centroid along n.
        h = self.mlp(p)
        return p, torch.cat((h.mean(1), h.amax(1)), -1)


class TourEncoder(nn.Module):
    """Represent tours and local 2-opt transitions using sums of undirected edge embeddings."""

    def __init__(self, c):
        """Construct the shared edge MLP and store the displacement normalization threshold."""
        super().__init__()
        self.eps = c.numerics.eps
        m = c.model
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * c.data.coord_dim + 1 + c.derived.context_dim, m.edge_hidden_dim),
            nn.SiLU(),
            nn.Linear(m.edge_hidden_dim, m.latent_dim),
        )

    def edges(self, p, context, i, j):
        """Compute e_ij=MLP([midpoint,|diff|,distance,c]), indices [B,L] -> [B,L,d], differentiable."""
        batch = torch.arange(len(p), device=p.device)[:, None]
        a, b = p[batch, i], p[batch, j]  # Each endpoint gather is [B,L,2].
        diff = (a - b).abs()
        ctx = context[:, None, :].expand(-1, i.size(1), -1)
        return self.edge_mlp(
            torch.cat(((a + b) / 2, diff, diff.norm(dim=-1, keepdim=True), ctx), -1)
        )

    def edge_bank(self, p, ctx):
        """Cache symmetric e_ij [B,n,n,d] using each unordered pair once. Gradients follow edges."""
        b, n, _ = p.shape
        i, j = torch.triu_indices(n, n, device=p.device)
        values = self.edges(p, ctx, i.expand(b, -1), j.expand(b, -1))
        bank = values.new_empty(b, n, n, values.size(-1))
        bank[:, i, j] = bank[:, j, i] = values
        return bank

    def forward(self, p, ctx, y, moves, bank=None):
        """Return z=sum(e)/sqrt(n) [B,d], unit directions and raw dz [B,M,d] for [B,n] tours.

        Each dz is the signed sum of two inserted and two removed edges. Gradients reach both encoders.
        """
        a, b, c, d = endpoints(y, moves)
        left = torch.cat((y, a, b, a, c), 1)
        right = torch.cat((y.roll(-1, 1), c, d, b, d), 1)
        # One edge list [B,n+4M,d] ordered tour, add(ac), add(bd), remove(ab), remove(cd).
        if bank is None:
            values = self.edges(p, ctx, left, right)
        else:
            rows = torch.arange(len(y), device=y.device)[:, None]
            values = bank[rows, left, right]
        n = y.size(1)
        z = values[:, :n].sum(1) / math.sqrt(n)
        ac, bd, ab, cd = values[:, n:].chunk(4, dim=1)
        dz = ((ac - ab) + (bd - cd)) / math.sqrt(n)
        return z, dz / dz.norm(dim=-1, keepdim=True).clamp_min(self.eps), dz


class MetricNetwork(nn.Module):
    """Predict a bounded SPD precision matrix from the instance and incumbent embeddings."""

    def __init__(self, c):
        """Build the metric MLP with its configured near-identity initialization."""
        super().__init__()
        self.c = c
        m = c.model
        layers = []
        width = c.derived.context_dim + m.latent_dim
        for _ in range(m.metric_hidden_layers):
            layers.extend([nn.Linear(width, m.metric_hidden_dim), nn.SiLU()])
            width = m.metric_hidden_dim
        final = nn.Linear(width, c.derived.metric_outputs)
        with torch.no_grad():
            final.weight.mul_(m.metric_final_weight_init_scale)
            final.bias.zero_()
            final.bias[: m.latent_dim].fill_(
                math.log(
                    (m.metric_initial_diagonal - m.diagonal_min)
                    / (m.diagonal_max - m.metric_initial_diagonal)
                )
            )
        self.mlp = nn.Sequential(*layers, final)

    def forward(self, ctx, z, return_factor=False):
        """G=diag(g)+UU^T. [B,2h],[B,d] -> [B,d,d], optional U [B,d,r]; gradients to metric/inputs."""
        m = self.c.model
        raw = self.mlp(torch.cat((ctx, z), -1))
        diag = m.diagonal_min + (m.diagonal_max - m.diagonal_min) * raw[:, : m.latent_dim].sigmoid()
        # Recover V[b,i,l] from the row-major flat factor, then bound its per-instance Frobenius norm.
        v = raw[:, m.latent_dim :].reshape(-1, m.latent_dim, m.metric_rank)
        norm = (
            v.square()
            .sum((-2, -1), keepdim=True)
            .clamp_min(self.c.numerics.norm_squared_floor)
            .sqrt()
        )
        u = m.low_rank_max_norm * v / (1 + norm)
        # G[b,i,j] = I[i=j]*diag[b,i] + sum_l U[b,i,l]*U[b,j,l].
        g = torch.diag_embed(diag) + u @ u.mT
        return (g, u) if return_factor else g


class MoveDecoder(nn.Module):
    """Score each feasible move against a latent perturbation."""

    def __init__(self, c):
        """Initialize W to the latent identity matrix and store the softmax temperature."""
        super().__init__()
        self.weight = nn.Parameter(torch.eye(c.model.latent_dim))
        self.temperature = c.model.decoder_temperature

    def forward(self, delta, directions, weight=None):
        """Compute v_a^T W delta_q/T, [B,Q,d],[B,M,d],[B,d,d] or [d,d] -> [B,Q,M], differentiable."""
        weight = self.weight if weight is None else weight
        mapped = delta @ weight.mT  # Row q contains the transpose of W delta_q [B,Q,d].
        return mapped @ directions.mT / self.temperature  # Contract latent d only.


class Model(nn.Module):
    """Compose the local chart and expose the metric and decoder for their respective stages."""

    def __init__(self, c):
        """Initialize modules in v2 order to preserve seeded parameter initialization."""
        super().__init__()
        self.instance_encoder = InstanceEncoder(c)
        self.tour_encoder = TourEncoder(c)
        self.metric = MetricNetwork(c)
        self.decoder = MoveDecoder(c)

    def forward(self, coords, tours, moves):
        """Encode coords [B,n,2], tours [B,n] and moves [B,M,2] in a differentiable chart.

        Return context [B,2h], tour latent [B,d], unit directions [B,M,d] and raw
        displacements [B,M,d]. Geometry fitting and decoding use these shared features.
        """
        centered, context = self.instance_encoder(coords)
        latent, directions, displacements = self.tour_encoder(centered, context, tours, moves)
        return context, latent, directions, displacements
