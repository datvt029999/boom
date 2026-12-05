import torch
from torch import nn
from torch.nn import functional as F


class SolutionEncoder(nn.Module):
    def __init__(self, hidden_dim, latent_dim, readout_hidden, attr_dim, edge_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.src = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.dst = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.edge = nn.Linear(edge_dim, hidden_dim)
        self.node = nn.Linear(hidden_dim, hidden_dim)
        self.attr = nn.Linear(attr_dim, hidden_dim, bias=False)
        self.readout = nn.Sequential(
            nn.Linear(2 * hidden_dim, readout_hidden),
            nn.SiLU(),
            nn.Linear(readout_hidden, latent_dim),
        )

    def forward(self, h, nbr, rd, attributes):
        """Encode tours as raw u[B,T,d]. Gather h[B,N,H] by node-indexed nbr[B,T,N,2], add distances rd[B,T,N,2], then pool node messages with attributes[B,T,N,2]."""
        batch = torch.arange(len(h), device=h.device)[:, None, None, None]
        source = self.src(h)[batch, nbr]
        msg = F.silu(source + self.dst(h)[:, None, :, None] + self.edge(rd[..., None]))
        nodes = F.silu(self.node(h)[:, None] + self.attr(attributes) + msg.mean(-2))
        return self.readout(torch.cat((nodes.mean(-2), nodes.amax(-2)), -1))
