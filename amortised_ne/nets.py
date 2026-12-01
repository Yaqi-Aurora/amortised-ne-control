"""Game encoders: the frozen behavioural recogniser and the action-equivariant encoder.

Both encoders treat a game as a bipartite graph between row and column actions with
payoff pairs on the edges. Row and column actions share every function, so the
outputs are equivariant to action relabelling, and symmetric pooling makes the
global outputs invariant to exchanging the players.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Union

import torch
from torch import nn

WEIGHTS = Path(__file__).resolve().parents[1] / 'weights' / 'recogniser'


def strategic_center_payoffs(a: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Remove payoff offsets that do not affect unilateral incentives."""
    if a.shape != b.shape or a.ndim < 2:
        raise ValueError('a and b must have the same shape (..., m, n)')
    return a - a.mean(dim=-2, keepdim=True), b - b.mean(dim=-1, keepdim=True)


class BehaviourGameEncoder(nn.Module):
    """Relabelling-invariant game encoder used by the frozen recogniser (GELU, no anchor)."""

    def __init__(self, hidden_dim: int = 64, latent_dim: int = 16, message_passing_steps: int = 2,
                 strategic_centering: bool = True) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.latent_dim = int(latent_dim)
        self.message_passing_steps = int(message_passing_steps)
        self.strategic_centering = bool(strategic_centering)
        self.edge_mlp = nn.Sequential(nn.Linear(2, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim), nn.GELU())
        self.message_mlp = nn.Sequential(nn.Linear(3 * hidden_dim, hidden_dim), nn.GELU(),
                                         nn.Linear(hidden_dim, hidden_dim), nn.GELU())
        self.update_mlp = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU(),
                                        nn.Linear(hidden_dim, hidden_dim))
        self.action_norm = nn.LayerNorm(hidden_dim)
        self.global_mlp = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU(),
                                        nn.Linear(hidden_dim, hidden_dim), nn.GELU())
        self.global_norm = nn.LayerNorm(hidden_dim)
        self.latent_head = nn.Linear(hidden_dim, latent_dim)

    def forward(self, matrix_a: torch.Tensor, matrix_b: torch.Tensor) -> torch.Tensor:
        if matrix_a.shape != matrix_b.shape or matrix_a.ndim != 3:
            raise ValueError('matrix_a and matrix_b must have shape (batch, rows, columns)')
        if self.strategic_centering:
            matrix_a, matrix_b = strategic_center_payoffs(matrix_a, matrix_b)
        row_edges = self.edge_mlp(torch.stack([matrix_a, matrix_b], dim=-1))
        column_edges = self.edge_mlp(torch.stack([matrix_b, matrix_a], dim=-1))
        row_states = row_edges.mean(dim=2)
        column_states = column_edges.mean(dim=1)
        for _ in range(self.message_passing_steps):
            batch_size, rows, columns, _ = row_edges.shape
            row_grid = row_states.unsqueeze(2).expand(batch_size, rows, columns, self.hidden_dim)
            column_grid = column_states.unsqueeze(1).expand(batch_size, rows, columns, self.hidden_dim)
            row_messages = self.message_mlp(torch.cat([row_grid, column_grid, row_edges], dim=-1)).mean(dim=2)
            column_messages = self.message_mlp(torch.cat([column_grid, row_grid, column_edges], dim=-1)).mean(dim=1)
            row_states = self.action_norm(row_states + self.update_mlp(torch.cat([row_states, row_messages], dim=-1)))
            column_states = self.action_norm(
                column_states + self.update_mlp(torch.cat([column_states, column_messages], dim=-1)))
        row_global = row_states.mean(dim=1)
        column_global = column_states.mean(dim=1)
        symmetric = torch.cat([row_global + column_global, torch.abs(row_global - column_global)], dim=-1)
        return self.latent_head(self.global_norm(self.global_mlp(symmetric)))


class Recognizer(nn.Module):
    """Frozen payoff recogniser: width 128, two message passes, 12-d atlas coordinates.

    Implemented following "On the Geometry of Games and Their Solvers"
    (https://arxiv.org/abs/2605.29919); its outputs are the standardised atlas coordinates.
    """

    def __init__(self, dimension: int = 12) -> None:
        super().__init__()
        self.encoder = BehaviourGameEncoder(hidden_dim=128, latent_dim=dimension, message_passing_steps=2)

    def forward(self, matrix_a: torch.Tensor, matrix_b: torch.Tensor) -> torch.Tensor:
        return self.encoder(matrix_a, matrix_b)


def recogniser_state(seed: int, root: Union[str, Path] = WEIGHTS) -> dict:
    """State dict of the frozen recogniser for one seed, imported with scripts/00_import_recogniser.py."""
    path = Path(root) / f'seed{seed}.pt'
    if not path.exists():
        raise FileNotFoundError(
            f'{path} not found. The recogniser weights are not distributed: train the recogniser with the '
            'code of "On the Geometry of Games and Their Solvers" (https://arxiv.org/abs/2605.29919) and '
            'import it with scripts/00_import_recogniser.py (see README).')
    state = torch.load(path, map_location='cpu', weights_only=True)
    return state['model'] if 'model' in state else state


@dataclass
class EncoderOutput:
    z: torch.Tensor
    row_features: torch.Tensor
    column_features: torch.Tensor
    global_features: torch.Tensor


class SymmetryAwareGameEncoder(nn.Module):
    """Action-equivariant encoder whose per-action features feed the initialiser head.

    Only the action features are used downstream; the global branch and latent head are
    kept so that parameter initialisation and checkpoints match the paper's runs.
    """

    def __init__(self, hidden_dim: int = 64, output_dim: int = 5, message_passing_steps: int = 2,
                 strategic_centering: bool = True, output_activation: str = 'sigmoid') -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.output_dim = int(output_dim)
        self.message_passing_steps = int(message_passing_steps)
        self.strategic_centering = bool(strategic_centering)
        self.output_activation = output_activation
        self.cell_mlp = nn.Sequential(nn.Linear(2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.message_mlp = nn.Sequential(nn.Linear(3 * hidden_dim, hidden_dim), nn.ReLU(),
                                         nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.update_mlp = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.ReLU(),
                                        nn.Linear(hidden_dim, hidden_dim))
        self.action_norm = nn.LayerNorm(hidden_dim)
        self.global_mlp = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.ReLU(),
                                        nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.global_norm = nn.LayerNorm(hidden_dim)
        self.z_head = nn.Linear(hidden_dim, output_dim)

    @staticmethod
    def _structural_anchor(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        absolute = 0.5 * (a.abs().mean(dim=(-2, -1)) + b.abs().mean(dim=(-2, -1)))
        quadratic = 0.5 * (a.square().mean(dim=(-2, -1)) + b.square().mean(dim=(-2, -1)))
        peak = 0.5 * (a.abs().amax(dim=(-2, -1)) + b.abs().amax(dim=(-2, -1)))
        row_strength = a.square().mean(dim=-1).sqrt()
        column_strength = b.square().mean(dim=-2).sqrt()
        dispersion = 0.5 * (row_strength.std(dim=-1, unbiased=False) + column_strength.std(dim=-1, unbiased=False))
        interaction = (a * b).mean(dim=(-2, -1)).abs()
        return torch.log1p(torch.stack([absolute, quadratic, peak, dispersion, interaction], dim=-1))

    def encode(self, a: torch.Tensor, b: torch.Tensor) -> EncoderOutput:
        if a.shape != b.shape or a.ndim != 3:
            raise ValueError('a and b must have shape (batch, rows, columns)')
        if self.strategic_centering:
            a, b = strategic_center_payoffs(a, b)
        row_cells = self.cell_mlp(torch.stack([a, b], dim=-1))
        column_cells = self.cell_mlp(torch.stack([b, a], dim=-1))
        row_features = row_cells.mean(dim=2)
        column_features = column_cells.mean(dim=1)
        for _ in range(self.message_passing_steps):
            batch_size, n_rows, n_cols, _ = row_cells.shape
            row_state = row_features.unsqueeze(2).expand(batch_size, n_rows, n_cols, self.hidden_dim)
            column_state = column_features.unsqueeze(1).expand(batch_size, n_rows, n_cols, self.hidden_dim)
            row_messages = self.message_mlp(torch.cat([row_state, column_state, row_cells], dim=-1)).mean(dim=2)
            column_messages = self.message_mlp(torch.cat([column_state, row_state, column_cells], dim=-1)).mean(dim=1)
            row_features = self.action_norm(row_features + self.update_mlp(torch.cat([row_features, row_messages], dim=-1)))
            column_features = self.action_norm(
                column_features + self.update_mlp(torch.cat([column_features, column_messages], dim=-1)))
        row_global = row_features.mean(dim=1)
        column_global = column_features.mean(dim=1)
        symmetric_global = torch.cat([row_global + column_global, torch.abs(row_global - column_global)], dim=-1)
        global_features = self.global_norm(self.global_mlp(symmetric_global))
        z_logits = self._structural_anchor(a, b) + 0.05 * torch.tanh(self.z_head(global_features))
        if self.output_activation == 'sigmoid':
            z = torch.sigmoid(z_logits)
        elif self.output_activation == 'softmax':
            z = torch.softmax(z_logits, dim=-1)
        else:
            z = z_logits
        return EncoderOutput(z=z, row_features=row_features, column_features=column_features,
                             global_features=global_features)
