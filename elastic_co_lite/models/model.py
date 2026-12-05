from torch import nn
from torch import Tensor

from models.decoder import Decoder
from models.instance_encoder import InstanceEncoder
from models.metric_network import (
    MetricNetwork,
    factor_sample,
    metric_covariance,
    metric_trace,
    multiplier,
)
from models.normalization import Normalizer, ReferenceScale
from models.solution_encoder import SolutionEncoder
from problems.tsp.adapter import relations


class ElasticCO(nn.Module):
    """ELASTIC-CO Lite with four learned modules and frozen-at-evaluation statistics."""

    def __init__(self, config):
        super().__init__()
        instance = config["instance_encoder"]
        solution = config["solution_encoder"]
        metric = config["metric"]
        decoder = config["decoder"]
        self.hidden_dim = config["hidden_dim"]
        self.context_dim = config["context_dim"]
        self.latent_dim = config["latent_dim"]
        self.rank = metric["rank"]
        self.I = InstanceEncoder(
            config["input_dim"],
            self.hidden_dim,
            self.context_dim,
            instance["layers"],
            instance["heads"],
            instance["ff_dim"],
        )
        self.E = SolutionEncoder(
            self.hidden_dim,
            self.latent_dim,
            solution["readout_hidden"],
            solution["attr_dim"],
            solution["edge_dim"],
        )
        self.M = MetricNetwork(
            self.context_dim, self.latent_dim, metric["hidden_dim"], self.rank
        )
        self.D = Decoder(
            self.hidden_dim,
            self.context_dim,
            self.latent_dim,
            decoder["film_hidden"],
            decoder["score_dim"],
        )
        self.normalizer = Normalizer(self.latent_dim)
        self.scale = ReferenceScale()

    def forward(
        self, x: Tensor, d_scaled: Tensor, tours: Tensor, *, return_encoding=False
    ):
        """Return symmetric edge logits [B,T,N,N].

        x contains raw coordinates and closeness [B,N,3]. d_scaled is sqrt(N)
        times the Euclidean distance matrix [B,N,N]. tours contains T node
        permutations per instance [B,T,N]. Training can request the same
        instance and solution encodings for the geometry objective.
        """
        h, c = self.encode_instance(x, d_scaled)
        u = self.encode_raw(h, d_scaled, tours)
        q, k = self.prepare_decoder(h, c, u)
        logits = self.score_dense(q, k, d_scaled)
        if return_encoding:
            return logits, h, c, u
        return logits

    def encode_instance(self, x, d_scaled):
        return self.I(x, d_scaled)

    def encode_raw(self, h, d_scaled, tours):
        return self.E(h, *relations(d_scaled, tours))

    def normalize(self, u):
        return self.normalizer.snapshot().normalize(u)

    def denormalize(self, z):
        return self.normalizer.snapshot().denormalize(z)

    def metric_factors(self, c, z):
        return self.M(c, z)

    metric_covariance = staticmethod(metric_covariance)
    metric_trace = staticmethod(metric_trace)

    def sample_noise(self, factors, xi1, xi2, alpha=1.0):
        _, diagonal, low_rank = factors
        scale = multiplier(factors, self.scale.snapshot())
        return factor_sample(diagonal, low_rank, scale, xi1, xi2, alpha)

    def prepare_decoder(self, h, c, u):
        return self.D.prepare(h, c, u)

    def score_dense(self, q, k, d_scaled):
        return self.D.score_dense(q, k, d_scaled)

    def score_pairs(self, q, k, d_scaled, pairs):
        return self.D.score_pairs(q, k, d_scaled, pairs)

    def counts(self):
        return {
            name: sum(
                p.numel() for p in getattr(self, name).parameters() if p.requires_grad
            )
            for name in ("I", "E", "M", "D")
        }
