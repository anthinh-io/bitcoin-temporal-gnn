"""AddGraph: GCN, contextual attention (or mean pooling), GRU and the anomaly score of an Edge."""

import torch
from torch import nn
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_undirected


def snapshot_edge_index(edges, n_nodes, device=None):
    """edge_index (2, E) of one snapshot for GCNConv: both directions, duplicates removed."""
    edge_index = torch.as_tensor(edges.T.copy(), dtype=torch.long, device=device)
    return to_undirected(edge_index, num_nodes=n_nodes)


class GCN(nn.Module):
    """Eq. 1–4: Current^t = GCN_L(H^{t-1}).

    ReLU after every layer, the last one included; dropout only between layers.
    """

    def __init__(self, dim, num_layers, dropout):
        super().__init__()
        self.convs = nn.ModuleList(GCNConv(dim, dim, bias=False) for _ in range(num_layers))
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, edge_index):
        for layer, conv in enumerate(self.convs, start=1):
            h = torch.relu(conv(h, edge_index))
            if layer < len(self.convs):
                h = self.dropout(h)
        return h


class ContextualAttention(nn.Module):
    """Eq. 5–10: Short^t = CAB(H^{t-ω}; ...; H^{t-1}), one attention over the window per node.

    q_h is Q_h and r is r. Eq. 5 stacks the window into C_h (n, ω, d), eq. 6 scores it (n, ω),
    eq. 7 takes the softmax, eq. 8 the weighted sum (n, d).
    """

    def __init__(self, dim, attention_dim):
        super().__init__()
        self.q_h = nn.Linear(dim, attention_dim, bias=False)
        self.r = nn.Linear(attention_dim, 1, bias=False)

    def weights(self, window):
        """Eq. 6–7: weights (n, ω) over the window, oldest snapshot first; each row sums to 1."""
        e = self.r(torch.tanh(self.q_h(torch.stack(window, dim=1)))).squeeze(-1)
        return torch.softmax(e, dim=1)

    def forward(self, window):
        a = self.weights(window)
        return (a.unsqueeze(-1) * torch.stack(window, dim=1)).sum(dim=1)


class MeanPooling(nn.Module):
    """RQ2 branch in place of CAB: Short^t is the uniform mean, 1/ω each, over the same window.

    Returns (n, d).
    """

    def forward(self, window):
        return torch.stack(window, dim=1).mean(dim=1)


class GRU(nn.Module):
    """Eq. 11–15: H^t = GRU(Current^t, Short^t).

    u_p, w_p are U_P, W_P (bias b_P); u_r, w_r are U_R, W_R (bias b_R); u_c, w_c are U_c, W_c,
    with no bias in eq. 14. Eq. 12 is the update gate, eq. 13 the reset gate, eq. 14 the
    candidate, eq. 15 the output.
    """

    def __init__(self, dim):
        super().__init__()
        self.u_p = nn.Linear(dim, dim, bias=False)
        self.w_p = nn.Linear(dim, dim)
        self.u_r = nn.Linear(dim, dim, bias=False)
        self.w_r = nn.Linear(dim, dim)
        self.u_c = nn.Linear(dim, dim, bias=False)
        self.w_c = nn.Linear(dim, dim, bias=False)

    def forward(self, current, short):
        p = torch.sigmoid(self.u_p(current) + self.w_p(short))
        r = torch.sigmoid(self.u_r(current) + self.w_r(short))
        h_tilde = torch.tanh(self.u_c(current) + self.w_c(r * short))
        return (1 - p) * short + p * h_tilde


class EdgeScore(nn.Module):
    """Eq. 16: f(i, j) = w * sigmoid(beta * (||a * h_i + b * h_j||^2 - mu)), w = 1."""

    def __init__(self, dim, beta, mu):
        super().__init__()
        bound = dim**-0.5
        self.a = nn.Parameter(torch.empty(dim).uniform_(-bound, bound))
        self.b = nn.Parameter(torch.empty(dim).uniform_(-bound, bound))
        self.beta = beta
        self.mu = mu

    def forward(self, h, pairs):
        """Scores (k,) of node pairs (k, 2) under hidden states h (n, d)."""
        z = self.a * h[pairs[:, 0]] + self.b * h[pairs[:, 1]]
        return torch.sigmoid(self.beta * (z.pow(2).sum(dim=1) - self.mu))


class AddGraph(nn.Module):
    """One step per snapshot: H^t from the window [H^{t-ω}; ...; H^{t-1}] and the Edges of t.

    H^0 is a fixed buffer, not learned. The pooling module (CAB, or the mean in the mean branch)
    is built last, inside its own fork of the torch RNG: with the same seed both branches start
    from the same GCN, GRU and score weights and draw the same dropout masks.
    """

    def __init__(self, n_nodes, config):
        super().__init__()
        dim = config.hidden_dim
        bound = dim**-0.5
        generator = torch.Generator().manual_seed(config.seed)
        h0 = torch.empty(n_nodes, dim).uniform_(-bound, bound, generator=generator)
        self.register_buffer("h0", h0)
        self.window_size = config.window
        self.gcn = GCN(dim, config.num_layers, config.dropout)
        self.gru = GRU(dim)
        self.score = EdgeScore(dim, config.beta, config.mu)
        with torch.random.fork_rng(devices=[]):
            if config.branch == "attention":
                self.pool = ContextualAttention(dim, attention_dim=dim)
            else:
                self.pool = MeanPooling()

    @property
    def n_nodes(self):
        return self.h0.shape[0]

    def initial_window(self):
        """Window before the first snapshot: ω copies of H^0."""
        return [self.h0] * self.window_size

    def forward(self, window, edge_index):
        """Eq. 1: Current^t from H^{t-1}; eq. 10: Short^t by CAB, or by the mean of the window
        in the mean branch; eq. 11: H^t by the GRU.
        """
        current = self.gcn(window[-1], edge_index)
        short = self.pool(window)
        return self.gru(current, short)


def advance_window(window, h):
    """Drop H^{t-ω} and append H^t, detached: no gradient flows across snapshots."""
    return [*window[1:], h.detach()]
