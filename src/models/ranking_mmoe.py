"""
Mixture-of-Experts multi-task ranking model. Takes the (user, candidate-item)
pair surfaced by retrieval and jointly predicts watch-completion, like,
share, and skip — the same shared-representation-plus-task-towers pattern
described in ByteDance's Monolith paper, simplified to a standard MMoE.

Predicting several correlated engagement signals from shared experts, rather
than training one model per label, is what lets the ranking score reflect
"will they actually watch this" and not just "will they tap like" — a single
metric is easy to game and doesn't match what the feed is actually trying to
optimize.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class Expert(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: list[int]):
        super().__init__()
        dims = [in_dim] + hidden_dims
        layers: list[nn.Module] = []
        for d_in, d_out in zip(dims, dims[1:]):
            layers += [nn.Linear(d_in, d_out), nn.ReLU()]
        self.net = nn.Sequential(*layers)
        self.out_dim = dims[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Gate(nn.Module):
    def __init__(self, in_dim: int, num_experts: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, num_experts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.linear(x), dim=-1)  # (batch, num_experts)


class MMoERankingModel(nn.Module):
    TASKS = ["watch_completion", "like", "share", "skip"]

    def __init__(
        self,
        in_dim: int,
        num_experts: int = 4,
        expert_hidden_dims: list[int] | None = None,
        tower_hidden_dim: int = 64,
    ):
        super().__init__()
        expert_hidden_dims = expert_hidden_dims or [256, 128]
        self.experts = nn.ModuleList([Expert(in_dim, expert_hidden_dims) for _ in range(num_experts)])
        expert_out_dim = self.experts[0].out_dim

        self.gates = nn.ModuleDict({task: Gate(in_dim, num_experts) for task in self.TASKS})
        self.task_towers = nn.ModuleDict(
            {
                task: nn.Sequential(
                    nn.Linear(expert_out_dim, tower_hidden_dim),
                    nn.ReLU(),
                    nn.Linear(tower_hidden_dim, 1),
                )
                for task in self.TASKS
            }
        )

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        expert_outputs = torch.stack([e(features) for e in self.experts], dim=1)  # (batch, num_experts, expert_out_dim)

        predictions = {}
        for task in self.TASKS:
            gate_weights = self.gates[task](features).unsqueeze(-1)  # (batch, num_experts, 1)
            task_input = (expert_outputs * gate_weights).sum(dim=1)   # (batch, expert_out_dim)
            predictions[task] = torch.sigmoid(self.task_towers[task](task_input)).squeeze(-1)
        return predictions


def combine_score(predictions: dict[str, torch.Tensor], weights: dict[str, float]) -> torch.Tensor:
    """Weighted combination into a single ranking score. `skip` is
    subtracted rather than added since it's an explicit negative signal."""
    score = (
        weights["watch_completion"] * predictions["watch_completion"]
        + weights["like"] * predictions["like"]
        + weights["share"] * predictions["share"]
        - weights["skip"] * predictions["skip"]
    )
    return score
