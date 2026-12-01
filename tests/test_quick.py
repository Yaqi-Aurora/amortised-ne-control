"""Quick checks (about one minute): run ``pytest -q`` from the repository root."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from amortised_ne import lean  # noqa: E402
from amortised_ne.controller import Controller, collect, ppo_update, rolling_oracle, run_controller  # noqa: E402
from amortised_ne.games import accepted, build_games  # noqa: E402
from amortised_ne.initialiser import AtlasInitialiser, mixture_rollout, starts_and_context  # noqa: E402
from amortised_ne.multisize import Round2Env  # noqa: E402
from amortised_ne.nets import Recognizer  # noqa: E402
from amortised_ne.solvers import BASE_STEPS, COSTS, EG, LIBRARY, SwitchEnv, observation_dim, run_fixed  # noqa: E402

torch.set_num_threads(1)


def _digest(a: np.ndarray, b: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes() + np.ascontiguousarray(b).tobytes()).hexdigest()


@pytest.mark.parametrize('n', [3, 4, 5])
def test_dev_panel_rebuilds_exactly(n: int) -> None:
    roots = np.load(ROOT / 'data' / 'panels' / 'small_games.npz')['dev']
    expected = json.loads((ROOT / 'data' / 'panels' / 'small_games_sha256.json').read_text())[f'dev_n{n}']
    a, b = build_games(n, roots)
    assert len(roots) == expected['games'] and _digest(a, b) == expected['payoff_sha256']
    assert np.abs(a).max() <= 1 and np.abs(b).max() <= 1


def test_panel_roots_pass_the_structural_filter() -> None:
    roots = np.load(ROOT / 'data' / 'panels' / 'small_games.npz')['evaluation'][:32]
    assert all(accepted(int(r)) for r in roots)


def _games(n: int, count: int = 16) -> tuple:
    roots = np.load(ROOT / 'data' / 'panels' / 'small_games.npz')['dev'][:count]
    a, b = build_games(n, roots)
    return torch.tensor(a), torch.tensor(b)


def test_fixed_solvers_respect_budget_and_simplex() -> None:
    a, b = _games(4)
    start = torch.full((len(a), 8), .25)
    z = torch.zeros(len(a), 12)
    for j in range(len(LIBRARY)):
        env = SwitchEnv(a, b, start, z, 50, initial=j)
        while not env.done.all():
            env.step(torch.zeros(env.size, dtype=torch.long), env.active, torch.zeros(env.size, dtype=torch.bool))
        assert (env.calls <= 50).all() and (env.operator_calls == env.calls).all()
        assert torch.allclose(env.theta[:, :4].sum(1), torch.ones(len(a))) and (env.theta >= 0).all()
        if j == EG:
            assert (env.calls % 2 == 0).all()


def test_lean_matches_torch_in_float64() -> None:
    a, b = _games(5, 4)
    alpha = np.asarray([BASE_STEPS[k] for k in LIBRARY])
    for j in range(len(LIBRARY)):
        start = torch.full((len(a), 10), .2, dtype=torch.float64)
        ref = run_fixed(a.double(), b.double(), start, torch.zeros(len(a), 12, dtype=torch.float64), j, 60)
        for g in range(len(a)):
            curve = lean.fixed_curve(a[g].double().numpy(), np.ascontiguousarray(b[g].double().numpy().T),
                                     start[g].numpy(), alpha, 60, j)
            assert np.allclose(curve, ref['curve'][g], atol=1e-12)


def test_initialiser_is_equivariant() -> None:
    torch.manual_seed(0)
    model = AtlasInitialiser(0, 'full', recogniser=Recognizer(12).state_dict()).eval()
    a, b = _games(3, 8)
    start, z = starts_and_context(model, a, b)
    assert z.shape == (8, 12) and torch.allclose(start[:, :3].sum(1), torch.ones(8))
    perm = torch.tensor([2, 0, 1])
    start_p, z_p = starts_and_context(model, a[:, perm][:, :, perm], b[:, perm][:, :, perm])
    assert torch.allclose(z, z_p, atol=1e-5)
    assert torch.allclose(start[:, :3][:, perm], start_p[:, :3], atol=1e-5)


def test_mixture_rollout_shape() -> None:
    a, b = _games(3, 4)
    x = torch.full((4, 3), 1 / 3)
    gap = mixture_rollout(a, b, x, x.clone(), torch.full((4, 7), 1 / 7), steps=20)
    assert gap.shape == (4, 20) and (gap >= 0).all()


def test_controller_one_ppo_update_and_deployment() -> None:
    torch.manual_seed(0)
    a, b = _games(3, 8)
    start = torch.full((8, 6), 1 / 3)
    z = torch.zeros(8, 12)
    policy = Controller(observation_dim(), observation_dim(True))
    env = SwitchEnv(a, b, start, z, 40, switch_cost=1e-4, interval=10)
    batch = collect(policy, env, scale=.01)
    logs = ppo_update(policy, torch.optim.Adam(policy.parameters(), lr=1e-4), batch, epochs=1, minibatch=64)
    assert np.isfinite(list(logs.values())).all()
    res = run_controller(policy, a, b, start, z, 40, {}, 10)
    assert (res['calls'] <= 40).all()
    _, labels = rolling_oracle(SwitchEnv(a, b, start, z, 30, switch_cost=1e-4, interval=10))
    assert labels['obs'].shape[1] == observation_dim()


def test_size_normalised_observation_width() -> None:
    a, b = build_games(10, np.load(ROOT / 'data' / 'panels' / 'small_games.npz')['dev'][:2])
    env = Round2Env(torch.tensor(a), torch.tensor(b), torch.full((2, 20), .1), torch.zeros(2, 12), 20)
    assert env.observe().shape == (2, 59) and sum(COSTS) == 8
