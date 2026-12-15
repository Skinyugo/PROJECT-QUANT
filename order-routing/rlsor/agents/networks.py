"""Recurrent actor-critic for the factorised (size, route, style) action space."""
from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    """MLP encoder -> GRU (temporal features) -> one categorical head per action
    dimension plus a value head. The encoder output is concatenated with the GRU
    output (skip connection) so instantaneous book features reach the heads directly.
    Set recurrent=False for the feed-forward ablation (research question 2).
    """

    def __init__(self, obs_dim: int, action_dims: Sequence[int], hidden: int = 128,
                 recurrent: bool = True):
        super().__init__()
        self.recurrent = recurrent
        self.hidden = hidden
        self.action_dims = tuple(action_dims)
        self.enc = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh())
        self.gru = nn.GRU(hidden, hidden, batch_first=True) if recurrent else None
        feat = 2 * hidden if recurrent else hidden
        self.heads = nn.ModuleList([nn.Linear(feat, d) for d in self.action_dims])
        self.value = nn.Linear(feat, 1)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)
        for h in self.heads:
            nn.init.orthogonal_(h.weight, gain=0.01)
        nn.init.orthogonal_(self.value.weight, gain=1.0)

    def initial_state(self, batch: int) -> torch.Tensor:
        return torch.zeros(1, batch, self.hidden)

    def forward(self, obs: torch.Tensor, h0: torch.Tensor | None = None
                ) -> Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor | None]:
        """obs: (B, T, D). Returns per-head logits (B, T, A_i), values (B, T), h."""
        e = self.enc(obs)
        if self.recurrent:
            if h0 is None:
                h0 = self.initial_state(obs.shape[0]).to(obs.device)
            g, h = self.gru(e, h0)
            z = torch.cat([e, g], dim=-1)
        else:
            z, h = e, h0
        logits = [head(z) for head in self.heads]
        return logits, self.value(z).squeeze(-1), h

    @staticmethod
    def dists(logits: List[torch.Tensor]) -> List[Categorical]:
        return [Categorical(logits=l) for l in logits]
