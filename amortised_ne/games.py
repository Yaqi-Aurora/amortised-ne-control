"""Two-player normal-form games: generators, payoff normalisation and panels.

Every game in the paper is identified by an integer root. ``hybrid_game(n, root)``
draws independent standard-Gaussian payoffs for even roots and a Dirichlet(1, ..., 1)
blend of ten structured families for odd roots; one root gives one game per size.
Payoffs are centred per player and divided by the shared maximum absolute centred
entry (floored at 1e-8), so every entry lies in [-1, 1].

Root lists for all panels ship in ``data/panels``; ``build_games`` regenerates the
float32 payoff arrays used in the paper from those roots.
"""
from __future__ import annotations

from typing import Dict, Iterable, Sequence, Tuple

import numpy as np

FAMILIES: Tuple[str, ...] = (
    'potential', 'zero_sum', 'cyclic', 'symmetric', 'anti_coordination', 'general_sum',
    'degenerate_coordination', 'boundary_support', 'interior_support', 'monotonicity_controlled')

# Structural acceptance used for every hybrid panel; applied to the 3x3 game of a root.
A_MONO_BOUNDS = (-1.2782804412897562, -0.6841871142470956)
Z_BOUNDS = (0.1, 0.9)
_EPS = 1e-8


def normalize_payoffs(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Centre each player's payoffs and divide by the shared max absolute entry."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a - a.mean()
    b = b - b.mean()
    span = max(np.max(np.abs(a), initial=0.0), np.max(np.abs(b), initial=0.0), 1e-8)
    return a / span, b / span


# ----------------------------------------------------------------------------- families
def _zero_sum(n: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n))
    a = a - a.mean()
    return normalize_payoffs(a, -a)


def _potential(n: int, seed: int, dummy_scale: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(n, n))
    row_dummy = dummy_scale * rng.normal(size=(n, 1))
    col_dummy = dummy_scale * rng.normal(size=(1, n))
    return normalize_payoffs(p + col_dummy, p + row_dummy)


def _cyclic(n: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    if n != 3:
        rng = np.random.default_rng(seed)
        a = rng.normal(size=(n, n))
        a = a - a.T
    else:
        a = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], dtype=float)
    return normalize_payoffs(a, -a)


def _symmetric(n: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n))
    return normalize_payoffs(a, a.T.copy())


def _anti_coordination(n: int, seed: int, noise: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    base = np.ones((n, n), dtype=float) - np.eye(n, dtype=float)
    a = base + noise * rng.normal(size=(n, n))
    b = base + noise * rng.normal(size=(n, n))
    return normalize_payoffs(a, b)


def _general_sum(n: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n))
    b = rng.normal(size=(n, n))
    return normalize_payoffs(a, b)


def _degenerate_coordination(n: int, seed: int, noise: float = 0.02) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    base = np.eye(n, dtype=float)
    a = base + noise * rng.normal(size=(n, n))
    b = base + noise * rng.normal(size=(n, n))
    diagonal_value = float(max(a.max(), b.max()))
    np.fill_diagonal(a, diagonal_value)
    np.fill_diagonal(b, diagonal_value)
    return normalize_payoffs(a, b)


def _boundary_support(n: int, seed: int, margin: float = 1.0,
                      noise: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = noise * rng.normal(size=(n, n))
    b = noise * rng.normal(size=(n, n))
    a[0, :] += margin
    b[:, 0] += margin
    return normalize_payoffs(a, b)


def _interior_support(n: int, seed: int, noise: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = np.zeros((n, n), dtype=float)
    for i in range(n):
        a[i, (i + 1) % n] = -1.0
        a[(i + 1) % n, i] = 1.0
    if noise > 0.0:
        perturbation = noise * rng.normal(size=(n, n))
        a = a + perturbation - perturbation.T
    return normalize_payoffs(a, -a)


def _monotonicity_controlled(n: int, seed: int, alpha: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    s = rng.normal(size=(n, n))
    z = rng.normal(size=(n, n))
    r = z - z.T
    return normalize_payoffs(alpha * s + r, alpha * s - r)


_GENERATORS = (_potential, _zero_sum, _cyclic, _symmetric, _anti_coordination, _general_sum,
               _degenerate_coordination, _boundary_support, _interior_support, _monotonicity_controlled)


def mixture_game(weights: Sequence[float], n: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Normalised blend of the ten families; family k uses seed ``seed + k``."""
    w = np.asarray(weights, dtype=float)
    w = w / float(w.sum())
    parts = [generator(n, seed + k) for k, generator in enumerate(_GENERATORS)]
    a = sum(weight * part[0] for weight, part in zip(w, parts))
    b = sum(weight * part[1] for weight, part in zip(w, parts))
    return normalize_payoffs(a, b)


def hybrid_game(n: int, root: int) -> Tuple[np.ndarray, np.ndarray]:
    """Gaussian game for even roots, Dirichlet blend of the ten families for odd roots."""
    if root % 2 == 0:
        rng = np.random.default_rng(root)
        a = rng.normal(size=(n, n))
        b = rng.normal(size=(n, n))
        return normalize_payoffs(a, b)
    rng = np.random.default_rng(root)
    weights = rng.dirichlet(np.ones(len(FAMILIES), dtype=float))
    return mixture_game(weights, n, root)


def family_game(family: str, n: int, root: int) -> Tuple[np.ndarray, np.ndarray]:
    """One pure family (used in the multi-size controller pools).

    At three actions the cyclic family is the rock-paper-scissors matrix for every
    root, so the pools use a root-dependent weighted cycle instead.
    """
    if family == 'hybrid':
        return hybrid_game(n, root)
    if family == 'cyclic' and n == 3:
        edge = np.random.default_rng(root).uniform(.5, 1.5, 3)
        a = np.array([[0., -edge[0], edge[2]], [edge[0], 0., -edge[1]], [-edge[2], edge[1], 0.]])
        return normalize_payoffs(a, -a)
    weights = np.zeros(len(FAMILIES))
    weights[FAMILIES.index(family)] = 1
    return mixture_game(weights, n, root)


def build_games(n: int, roots: Iterable[int], families: Sequence[str] | None = None
                ) -> Tuple[np.ndarray, np.ndarray]:
    """Float32 payoff arrays [G, n, n] for a list of roots (and optional families)."""
    roots = [int(r) for r in roots]
    families = ['hybrid'] * len(roots) if families is None else [str(f) for f in families]
    a, b = zip(*(family_game(f, n, r) for f, r in zip(families, roots)))
    return np.stack(a).astype(np.float32), np.stack(b).astype(np.float32)


# ----------------------------------------------------------------------------- acceptance
def _potential_gap(a: np.ndarray, b: np.ndarray) -> float:
    residual_sq, denom_sq = 0.0, 0.0
    rows, cols = a.shape
    for i in range(rows):
        for i_alt in range(rows):
            for j in range(cols):
                for j_alt in range(cols):
                    row_delta = a[i, j] - a[i_alt, j] - a[i, j_alt] + a[i_alt, j_alt]
                    col_delta = b[i, j] - b[i, j_alt] - b[i_alt, j] + b[i_alt, j_alt]
                    residual_sq += float((row_delta - col_delta) ** 2)
                    denom_sq += float(row_delta ** 2 + col_delta ** 2)
    return float(np.sqrt(residual_sq) / (np.sqrt(denom_sq) + _EPS))


def structural_diagnostics(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    """Potential, harmonic, zero-sum and symmetry coordinates plus signed monotonicity."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ac, bc = a - a.mean(), b - b.mean()
    denom = float(np.linalg.norm(ac) + np.linalg.norm(bc) + _EPS)
    zero_sum_gap = float(np.linalg.norm(ac + bc) / denom)
    symmetry_gap = float(np.linalg.norm(ac - bc.T) / denom)
    zs_part = 0.5 * (ac - bc)
    cyclic_strength = float(np.linalg.norm(0.5 * (zs_part - zs_part.T)))
    coupling = -0.5 * (a + b)
    block = np.block([[np.zeros((a.shape[0], a.shape[0])), coupling],
                      [coupling.T, np.zeros((a.shape[1], a.shape[1]))]])
    return dict(z_pot=float(max(0.0, 1.0 - _potential_gap(ac, bc))),
                z_harm=float(min(1.0, 2.0 * cyclic_strength / (denom + _EPS))),
                z_zs=float(max(0.0, 1.0 - zero_sum_gap)),
                z_sym=float(max(0.0, 1.0 - symmetry_gap)),
                a_mono=float(np.linalg.eigvalsh(block)[0]))


def accepted(root: int) -> bool:
    """Structural acceptance of a root, decided on its 3x3 hybrid game."""
    d = structural_diagnostics(*hybrid_game(3, root))
    return (A_MONO_BOUNDS[0] <= d['a_mono'] <= A_MONO_BOUNDS[1]
            and all(Z_BOUNDS[0] <= d[k] <= Z_BOUNDS[1] for k in ('z_pot', 'z_harm', 'z_zs', 'z_sym')))


def dedup_key(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Strategic, action- and player-relabelling-invariant duplicate signature."""
    a = a.astype(float) - a.mean(axis=-2, keepdims=True, dtype=float)
    b = b.astype(float) - b.mean(axis=-1, keepdims=True, dtype=float)
    pairs = np.stack([a.ravel(), b.ravel()], 1)
    v = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))].ravel()
    rev = pairs[:, ::-1]
    w = rev[np.lexsort((rev[:, 1], rev[:, 0]))].ravel()
    return v if tuple(v) <= tuple(w) else w


def sample_roots(count: int, generation_seed: int, sizes: Sequence[int] = (3, 4, 5),
                 exclude: Iterable[int] = (), low: int = 2 ** 62, high: int = 2 ** 63 - 100) -> np.ndarray:
    """Draw accepted roots whose games are distinct (L-inf > 1e-5 on dedup_key) at every size.

    Used to create new panels; the paper's panels are rebuilt from shipped root lists.
    """
    rng = np.random.default_rng(generation_seed)
    seen = set(int(r) for r in exclude)
    keys: Dict[int, list] = {n: [] for n in sizes}
    roots = []
    while len(roots) < count:
        root = int(rng.integers(low, high))
        if root in seen or not accepted(root):
            continue
        games = {n: hybrid_game(n, root) for n in sizes}
        new = {n: dedup_key(g[0].astype(np.float32), g[1].astype(np.float32)) for n, g in games.items()}
        if any(keys[n] and np.abs(np.asarray(keys[n]) - k).max(1).min() <= 1e-5 for n, k in new.items()):
            continue
        roots.append(root)
        seen.add(root)
        for n, k in new.items():
            keys[n].append(k)
    return np.asarray(roots, dtype=np.int64)
