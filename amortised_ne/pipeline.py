"""Data, caches and training/evaluation steps for the 3x3-5x5 pipeline (paper Sections 4-5).

All generated files live under one work directory (default ``runs/``):
  games/          payoff arrays rebuilt from the shipped root lists
  cache/          warm starts and z, step multipliers, fixed-solver references, oracle labels
  models/         trained checkpoints
  results/        evaluation outputs
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

from amortised_ne.controller import (Controller, behaviour_clone, collect, ppo_update, rolling_oracle,
                                     run_controller)
from amortised_ne.games import build_games
from amortised_ne.initialiser import load_initialiser, starts_and_context
from amortised_ne.solvers import FP, LIBRARY, OPT, SwitchEnv, observation_dim, run_fixed

PACKAGE = Path(__file__).resolve().parents[1]
DATA = PACKAGE / 'data'
SIZES = (3, 4, 5)
SEEDS = (0, 1, 2)
BUDGET = 200
INTERVAL = 10
SWITCH_COST = .01            # per switch, in units of the mean TRAIN Original Atlas + Optimistic AUC
STEP_GRID = (.125, .25, .5, 1., 2.)
ORACLE_CHUNK = 4096          # all TRAIN games of a size in one batch (label order matters for BC)


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)))


@dataclass
class Workspace:
    """Paths of one reproduction run."""

    root: Path = Path('runs')

    def __post_init__(self) -> None:
        self.root = Path(self.root)

    def path(self, *parts: str) -> Path:
        p = self.root.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    # ------------------------------------------------------------------ games
    def roots(self, split: str) -> np.ndarray:
        """Roots of 'train' (4,096), 'dev' (512) or 'evaluation' (1,024); shared by all sizes."""
        with np.load(DATA / 'panels' / 'small_games.npz') as raw:
            return raw[split].astype(np.int64)

    def games(self, split: str, n: int) -> Tuple[Tensor, Tensor, np.ndarray]:
        path = self.path('games', f'{split}_n{n}.npz')
        if not path.exists():
            roots = self.roots(split)
            a, b = build_games(n, roots)
            np.savez_compressed(path, a=a, b=b, roots=roots)
        with np.load(path) as raw:
            return torch.tensor(raw['a']), torch.tensor(raw['b']), raw['roots'].copy()

    # ------------------------------------------------------------------ initialiser
    def initialiser_checkpoint(self, kind: str, seed: int) -> Path:
        """kind: 'stageA', 'original' or 'refined'."""
        return self.path('models', 'initialiser', f'{kind}_seed{seed}.pt')

    def warm(self, split: str, n: int, seed: int) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Payoffs, Original Atlas start and z for one panel/size/seed (cached)."""
        a, b, _ = self.games(split, n)
        path = self.path('cache', f'warm_{split}_n{n}_s{seed}.pt')
        if not path.exists():
            model = load_initialiser(str(self.initialiser_checkpoint('original', seed)), seed)
            start, z = starts_and_context(model, a, b)
            torch.save((start, z), path)
        start, z = torch.load(path, weights_only=False)
        return a, b, start, z

    # ------------------------------------------------------------------ steps / references
    def step_multipliers(self) -> Dict[int, Dict[str, float]]:
        """Per-size multipliers selected by mean fixed-solver C=200 AUC on the first 1,024 TRAIN games."""
        path = self.path('cache', 'step_multipliers.json')
        if path.exists():
            return {int(k): v for k, v in json.loads(path.read_text()).items()}
        out = {}
        for n in SIZES:
            a, b, start, z = self.warm('train', n, 0)
            ids = torch.arange(1024)
            out[n] = {}
            for j, name in enumerate(LIBRARY):
                if j == FP:
                    out[n][name] = 1.
                    continue
                scores = {m: float(run_fixed(a[ids], b[ids], start[ids], z[ids], j, BUDGET, {name: m})['auc'].mean())
                          for m in STEP_GRID}
                out[n][name] = min(scores, key=lambda m: (scores[m], abs(np.log(m))))
            print('steps', n, out[n], flush=True)
        save_json(path, out)
        return out

    def reference(self, split: str, n: int, seed: int, budget: int = BUDGET) -> Dict[str, np.ndarray]:
        """Fixed-primitive AUCs [G, 7] from the Original Atlas start, plus the Optimistic curve."""
        path = self.path('cache', f'ref_{split}_n{n}_s{seed}_c{budget}.npz')
        if not path.exists():
            a, b, start, z = self.warm(split, n, seed)
            mult = self.step_multipliers()[n]
            auc, curves = [], []
            for j in range(len(LIBRARY)):
                r = run_fixed(a, b, start, z, j, budget, mult)
                auc.append(r['auc'])
                if j == OPT:
                    curves.append(r['curve'].astype(np.float32))
            np.savez_compressed(path, auc=np.stack(auc, 1).astype(np.float32), opt_curve=curves[0])
        with np.load(path) as raw:
            return {k: raw[k].copy() for k in raw.files}


class Pool:
    """TRAIN or DEV games of one size with Original Atlas starts and fixed references."""

    def __init__(self, ws: Workspace, split: str, n: int, seed: int) -> None:
        self.a, self.b, self.start, self.z = ws.warm(split, n, seed)
        r = ws.reference(split, n, seed)
        self.ref = torch.tensor(r['opt_curve'], dtype=torch.float32)
        self.auc = torch.tensor(r['auc'])
        self.n, self.mult = n, ws.step_multipliers()[n]
        self.scale = float(self.auc[:, OPT].mean())   # reward and switch-cost normaliser

    def env(self, ids: Tensor, reference: bool = True) -> SwitchEnv:
        return SwitchEnv(self.a[ids], self.b[ids], self.start[ids], self.z[ids], BUDGET, self.mult,
                         switch_cost=SWITCH_COST * self.scale, interval=INTERVAL,
                         reference=self.ref[ids] if reference else None)


# ----------------------------------------------------------------------------- oracle labels
def oracle_labels(ws: Workspace, n: int, seed: int) -> Dict[str, Tensor]:
    """Rolling-oracle behavioural-cloning labels on every TRAIN game of one size."""
    path = ws.path('cache', f'labels_n{n}_s{seed}.pt')
    if path.exists():
        return torch.load(path, weights_only=False)
    a, b, start, z = ws.warm('train', n, seed)
    scale = float(ws.reference('train', n, seed)['auc'][:, OPT].mean())   # numpy float32 mean, as in the paper runs
    mult = ws.step_multipliers()[n]
    parts, began = [], time.time()
    for lo in range(0, len(a), ORACLE_CHUNK):
        ids = torch.arange(lo, min(len(a), lo + ORACLE_CHUNK))
        env = SwitchEnv(a[ids], b[ids], start[ids], z[ids], BUDGET, mult, switch_cost=SWITCH_COST * scale,
                        interval=INTERVAL)
        _, lab = rolling_oracle(env)
        parts.append(lab)
        print(f'oracle n{n} s{seed}: {ids[-1] + 1}/{len(a)} games, {time.time() - began:.0f}s', flush=True)
    labels = {k: torch.cat([p[k] for p in parts]) for k in ('obs', 'active', 'legal', 'action')}
    torch.save(labels, path)
    return labels


# ----------------------------------------------------------------------------- controller training
@torch.no_grad()
def dev_evaluate(policy: Controller, pools: Dict[int, Pool]) -> Dict[str, float]:
    """Deterministic DEV solves; selection uses the mean over sizes of AUC / AUC(M1)."""
    policy.eval()
    out, rels = {}, []
    for n, pool in pools.items():
        env = pool.env(torch.arange(len(pool.a)))
        collect(policy, env, pool.scale, deterministic=True)
        res = env.result()
        rel = float(res['auc'].mean() / pool.auc[:, OPT].numpy().mean())
        rels.append(rel)
        out.update({f'dev{n}_rel': rel, f'dev{n}_switches': float(res['switches'].mean())})
    out['dev_rel'] = float(np.mean(rels))
    policy.train()
    return out


def train_controller(ws: Workspace, seed: int, updates: int = 1500, games_per_size: int = 64,
                     lr: float = 1e-4, critic_warmup: int = 50, eval_every: int = 50,
                     bc_epochs: int = 20) -> Dict[str, Any]:
    """Full controller: BC from rolling-oracle labels on all three sizes, then PPO."""
    torch.set_num_threads(1)
    # Build every input first: computing a missing cache can construct models and would
    # otherwise shift the random stream that initialises the controller.
    train = {n: Pool(ws, 'train', n, seed) for n in SIZES}
    dev = {n: Pool(ws, 'dev', n, seed) for n in SIZES}
    parts = [oracle_labels(ws, n, seed) for n in SIZES]
    labels = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    torch.manual_seed(seed)
    actor_dim, critic_dim = observation_dim(), observation_dim(True)
    policy = Controller(actor_dim, critic_dim)
    bc = behaviour_clone(policy, labels, bc_epochs)
    print(f'[controller s{seed}] BC', bc, flush=True)
    opt = torch.optim.Adam(policy.parameters(), lr=lr, eps=1e-5)
    rng = torch.Generator().manual_seed(seed + 7919)
    best, history, began = -float('inf'), [], time.time()
    out = ws.path('models', 'controller', f'full_seed{seed}.pt')
    config = dict(seed=seed, sizes=list(SIZES), budget=BUDGET, interval=INTERVAL, switch_cost=SWITCH_COST,
                  updates=updates, games=games_per_size * len(SIZES), lr=lr, critic_warmup=critic_warmup,
                  bc_epochs=bc_epochs, variant='B')
    for update in range(updates + 1):
        logs: Dict[str, Any] = dict(update=update)
        if update:
            batches = []
            for n in SIZES:
                pool = train[n]
                ids = torch.randint(len(pool.a), (games_per_size,), generator=rng)
                batches.append(collect(policy, pool.env(ids), pool.scale))
            batch = {k: torch.cat([x[k] for x in batches]) for k in batches[0]}
            logs.update(ppo_update(policy, opt, batch, actor_weight=float(update > critic_warmup)))
        if update % eval_every == 0 or update == updates:
            ev = dev_evaluate(policy, dev)
            logs.update(ev)
            if -ev['dev_rel'] > best:
                best = -ev['dev_rel']
                torch.save(dict(state_dict=policy.state_dict(), config=config, update=update, dev=ev,
                                actor_dim=actor_dim, critic_dim=critic_dim), out)
            print(f"[controller s{seed}] update {update} {time.time() - began:.0f}s DEV ratio {ev['dev_rel']:.4f}",
                  flush=True)
        history.append(logs)
    save_json(ws.path('results', 'controller', f'history_seed{seed}.json'), dict(bc=bc, history=history))
    return dict(best_dev_rel=-best, checkpoint=str(out))


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def solve(kind: str, a: Tensor, b: Tensor, start: Tensor, z: Tensor, budget: int,
          multipliers: Dict[str, float], policy: Optional[Controller] = None) -> Dict[str, Any]:
    """'optimistic' = fixed Optimistic from `start`; 'full' = the controller from `start`."""
    if kind == 'optimistic':
        return run_fixed(a, b, start, z, OPT, budget, multipliers)
    assert policy is not None
    return run_controller(policy, a, b, start, z, budget, multipliers, INTERVAL)
