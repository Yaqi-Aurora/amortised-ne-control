"""Full-L: one controller trained on 3, 4, 5, 10, 20, 50 and 100 actions (paper Sec. 5.6).

Same gate/router/critic architecture and seven primitives as Full, with size-normalised
observations (strategy-like vectors multiplied by the number of actions). Training pools mix
hybrid games with 10 single-family blocks; every episode starts from the Original Atlas start
or the uniform profile with probability 1/2. Steps are re-tuned per training size on uniform
starts; held-out sizes use the nearest training size. Evaluation uses compiled float64 solves
(``lean``) from uniform starts at C = 200, on sizes 3-100 with 15, 30 and 75 held out.
"""
from __future__ import annotations

import json
import time
from typing import Any, Dict, Tuple

import numpy as np
import torch
from torch import Tensor

from amortised_ne import lean
from amortised_ne.controller import Controller, collect, ppo_update, rolling_oracle
from amortised_ne.games import build_games
from amortised_ne.initialiser import load_initialiser, starts_and_context
from amortised_ne.pipeline import DATA, Workspace, save_json
from amortised_ne.solvers import BASE_STEPS, LIBRARY, OPT, SwitchEnv, pooled, run_fixed

TRAIN_SIZES = (3, 4, 5, 10, 20, 50, 100)
EVAL_SIZES = (3, 4, 5, 10, 15, 20, 30, 50, 75, 100)
HELD_OUT = (15, 30, 75)
STEP_GRID = (1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1., 2., 4.)
BUDGET, INTERVAL, SWITCH_COST, BLOCK = 200, 10, .01, 64
ACTOR_MODULES = {'fc1_sw_a', 'fc2_sw_a', 'sw_actions', 'fc1_sub_a', 'fc2_sub_a', 'actions'}


class Round2Env(SwitchEnv):
    """SwitchEnv with size-normalised pooled strategy, anchor and displacement features."""

    action_count = 7

    def observe(self) -> Tensor:
        n, m = self.n, self.theta.shape[1] - self.n
        scale = self.theta.new_tensor([n] * n + [m] * m)
        scalars = torch.stack((self.calls / self.budget, self.updates / self.budget,
                               self.dwell / self.budget, (1 + self.switches).log(),
                               self.prev_move, self.alignment, self.trend, self.oscillation), 1)
        parts = [self.z, pooled(self.theta * scale, n), pooled(self.prev_grad, n),
                 pooled(self.anchor * scale, n), pooled(self.prev_delta * scale, n),
                 torch.nn.functional.one_hot(self.active, self.action_count).to(self.theta), scalars]
        return torch.cat(parts, 1)


# ----------------------------------------------------------------------------- data
def pool_games(ws: Workspace, split: str, n: int) -> Tuple[Tensor, Tensor, np.ndarray]:
    path = ws.path('multisize', 'games', f'{split}_n{n}.npz')
    if not path.exists():
        with np.load(DATA / 'panels' / 'multisize_pools.npz') as raw:
            roots, family = raw[f'{split}_n{n}_roots'], raw[f'{split}_n{n}_family']
        a, b = build_games(n, roots, family)
        np.savez_compressed(path, a=a, b=b, roots=roots)
    with np.load(path) as raw:
        return torch.tensor(raw['a']), torch.tensor(raw['b']), raw['roots'].copy()


def eval_games(ws: Workspace, n: int) -> Tuple[Tensor, Tensor, np.ndarray]:
    path = ws.path('multisize', 'games', f'evaluation_n{n}.npz')
    if not path.exists():
        with np.load(DATA / 'panels' / 'multisize_evaluation.npz') as raw:
            roots = raw[f'n{n}']
        a, b = build_games(n, roots)
        np.savez_compressed(path, a=a, b=b, roots=roots)
    with np.load(path) as raw:
        return torch.tensor(raw['a']), torch.tensor(raw['b']), raw['roots'].copy()


def original_inputs(ws: Workspace, name: str, a: Tensor, b: Tensor, seed: int) -> Tuple[Tensor, Tensor]:
    """Original Atlas start and z (cached)."""
    path = ws.path('multisize', 'cache', f'original_{name}_s{seed}.pt')
    if not path.exists():
        model = load_initialiser(str(ws.initialiser_checkpoint('original', seed)), seed)
        torch.save(starts_and_context(model, a, b), path)
    return torch.load(path, weights_only=False)


def multipliers(ws: Workspace, n: int) -> Dict[str, float]:
    """Step multipliers tuned on the first 1,024 TRAIN games (uniform start, float64);
    held-out sizes use the nearest training size."""
    nearest = min(TRAIN_SIZES, key=lambda x: (abs(x - n), x))
    path = ws.path('multisize', 'cache', f'steps_n{nearest}.json')
    if not path.exists():
        a, b, _ = pool_games(ws, 'train', nearest)
        a, b = a[:1024].double(), b[:1024].double()
        scores: Dict[str, Dict[float, float]] = {}
        for j, name in enumerate(LIBRARY):
            scores[name] = {}
            for m in STEP_GRID:
                values = []
                for lo in range(0, len(a), BLOCK):
                    aa, bb = a[lo:lo + BLOCK], b[lo:lo + BLOCK]
                    start = torch.full((len(aa), 2 * nearest), 1 / nearest, dtype=aa.dtype)
                    z = torch.zeros((len(aa), 12), dtype=aa.dtype)
                    values.extend(run_fixed(aa, bb, start, z, j, BUDGET, {name: m})['auc'].tolist())
                scores[name][m] = float(np.mean(values))
        selected = {name: min(STEP_GRID, key=lambda h: (scores[name][h], abs(np.log(h)))) for name in LIBRARY}
        save_json(path, dict(selected=selected, scores={k: {str(m): v for m, v in s.items()} for k, s in scores.items()}))
        print('steps', nearest, selected, flush=True)
    return json.loads(path.read_text())['selected']


def alphas(ws: Workspace, n: int) -> np.ndarray:
    mult = multipliers(ws, n)
    return np.asarray([BASE_STEPS[name] * mult[name] for name in LIBRARY])


def fixed_curves(a: Tensor, b: Tensor, starts: np.ndarray, alpha: np.ndarray, solver: int,
                 budget: int = BUDGET) -> np.ndarray:
    return np.stack([lean.fixed_curve(np.ascontiguousarray(x, dtype=np.float64), np.ascontiguousarray(y.T, dtype=np.float64),
                                      st, alpha, budget, solver)
                     for x, y, st in zip(a.numpy(), b.numpy(), starts)])


def reference(ws: Workspace, split: str, n: int, seed: int, start: str, solver: int) -> Dict[str, np.ndarray]:
    """Fixed-solver curves on a pool from the uniform (seed-free) or Original Atlas start."""
    eff = seed if start == 'original' else 0
    path = ws.path('multisize', 'cache', 'references', f'{split}_n{n}_{start}_s{eff}_j{solver}.npz')
    if not path.exists():
        a, b, _ = pool_games(ws, split, n)
        if start == 'original':
            starts = original_inputs(ws, f'{split}_n{n}', a, b, seed)[0].numpy().astype(np.float64)
        else:
            starts = np.full((len(a), 2 * n), 1 / n)
        curve = fixed_curves(a, b, starts, alphas(ws, n), solver)
        np.savez_compressed(path, curve=curve, auc=np.trapz(curve, axis=1) / BUDGET)
    with np.load(path) as raw:
        return {k: raw[k].copy() for k in raw.files}


class Pool:
    """Multi-size TRAIN/DEV pool with the 50/50 Original-Atlas/uniform start protocol."""

    def __init__(self, ws: Workspace, n: int, split: str, seed: int) -> None:
        self.n = n
        self.a, self.b, self.roots = pool_games(ws, split, n)
        self.original_start, self.z = original_inputs(ws, f'{split}_n{n}', self.a, self.b, seed)
        self.uniform_start = torch.full((len(self.a), 2 * n), 1 / n)
        refs, aucs = [], []
        for start in ('uniform', 'original'):
            r = reference(ws, split, n, seed, start, OPT)
            refs.append(torch.tensor(r['curve'], dtype=torch.float32))
            aucs.append(r['auc'].copy())
        self.uniform_ref, self.original_ref = refs
        rng = np.random.default_rng(np.random.SeedSequence([20261122, n, seed, int(split == 'dev')]))
        self.original_mask = torch.zeros(len(self.a), dtype=torch.bool)
        self.original_mask[rng.permutation(len(self.a))[:len(self.a) // 2]] = True
        self.opt_auc = np.where(self.original_mask.numpy(), aucs[1], aucs[0])
        # Reward and switch-cost normaliser: mean TRAIN Optimistic AUC over both starts.
        self.scale = float(np.mean([float(reference(ws, 'train', n, seed, start, OPT)['auc'].mean())
                                    for start in ('uniform', 'original')]))
        self.mult = multipliers(ws, n)

    def env(self, ids: Tensor, generator: torch.Generator = None) -> Round2Env:
        original = self.original_mask[ids] if generator is None else torch.rand(len(ids), generator=generator) < .5
        start = torch.where(original[:, None], self.original_start[ids], self.uniform_start[ids])
        ref = torch.where(original[:, None], self.original_ref[ids], self.uniform_ref[ids])
        return Round2Env(self.a[ids], self.b[ids], start, self.z[ids], BUDGET, self.mult,
                         switch_cost=SWITCH_COST * self.scale, interval=INTERVAL, reference=ref)


# ----------------------------------------------------------------------------- training
def labels(ws: Workspace, pools: Dict[int, Pool], seed: int) -> Dict[str, Tensor]:
    """Rolling-oracle labels on every TRAIN game, in blocks of 64 games."""
    parts = []
    for n, pool in pools.items():
        path = ws.path('multisize', 'cache', 'labels', f's{seed}_n{n}.pt')
        if not path.exists():
            blocks, began = [], time.time()
            for lo in range(0, len(pool.a), BLOCK):
                _, lab = rolling_oracle(pool.env(torch.arange(lo, min(lo + BLOCK, len(pool.a)))))
                blocks.append({k: lab[k] for k in ('obs', 'active', 'legal', 'action')})
            torch.save({k: torch.cat([x[k] for x in blocks]) for k in blocks[0]}, path)
            print(f'labels n{n} s{seed}: {time.time() - began:.0f}s', flush=True)
        parts.append(torch.load(path, weights_only=False))
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


@torch.no_grad()
def dev_evaluate(policy: Controller, pools: Dict[int, Pool]) -> Dict[str, Any]:
    policy.eval()
    rows = {}
    for n, pool in pools.items():
        values = []
        for lo in range(0, len(pool.a), BLOCK):
            env = pool.env(torch.arange(lo, min(lo + BLOCK, len(pool.a))))
            collect(policy, env, pool.scale, deterministic=True)
            values.extend(env.result()['auc'])
        rows[str(n)] = float(np.mean(values) / pool.opt_auc.mean())
    policy.train()
    return dict(dev_rel=float(np.mean(list(rows.values()))), per_size=rows)


def train(ws: Workspace, seed: int, updates: int = 1500, episodes: int = 64, threads: int = 2) -> Dict[str, Any]:
    """BC (20 epochs) from rolling-oracle labels, then PPO; DEV selection every 50 updates."""
    torch.set_num_threads(threads)
    # Build every input first so that computing a missing cache cannot shift the random stream.
    tr = {n: Pool(ws, n, 'train', seed) for n in TRAIN_SIZES}
    dv = {n: Pool(ws, n, 'dev', seed) for n in TRAIN_SIZES}
    lab = labels(ws, tr, seed)
    torch.manual_seed(seed)
    actor_dim = tr[3].env(torch.arange(1)).observe().shape[1]
    policy = Controller(actor_dim, actor_dim + 10 * Round2Env.action_count)
    actor_params = [p for k, p in policy.named_parameters() if k.split('.')[1] in ACTOR_MODULES]
    bc_opt = torch.optim.Adam(actor_params, lr=1e-3)
    opt = torch.optim.Adam(policy.parameters(), lr=1e-4, eps=1e-5)
    rng = torch.Generator().manual_seed(seed + 7919)
    obs, active, legal, action = lab['obs'].float(), lab['active'], lab['legal'], lab['action']
    switch = (action != active).long()
    for _ in range(20):
        for ids in torch.randperm(len(obs)).split(1024):
            _, gate, route = policy.dists(obs[ids], torch.zeros(len(ids), policy.critic_dim), active[ids], legal[ids])
            loss = -(gate.log_prob(switch[ids]) + torch.where(switch[ids].bool(), route.log_prob(action[ids]), 0.)).mean()
            bc_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, 1.)
            bc_opt.step()
    del lab, obs, active, legal, action, switch
    out = ws.path('models', 'controller', f'full_l_seed{seed}.pt')
    best, history, began = float('inf'), [], time.time()
    for update in range(updates + 1):
        row: Dict[str, Any] = dict(update=update)
        if update:
            batches = []
            for pool in tr.values():
                env = pool.env(torch.randint(len(pool.a), (episodes,), generator=rng), generator=rng)
                batches.append(collect(policy, env, pool.scale))
            batch = {k: torch.cat([x[k] for x in batches]) for k in batches[0]}
            row.update(ppo_update(policy, opt, batch, actor_weight=float(update > 50)))
        if update % 50 == 0:
            dev = dev_evaluate(policy, dv)
            row.update(dev)
            if dev['dev_rel'] < best:
                best = dev['dev_rel']
                torch.save(dict(state_dict=policy.state_dict(), seed=seed, actor_dim=policy.actor_dim,
                                critic_dim=policy.critic_dim, actions=policy.action_count, dev=dev, update=update,
                                config=dict(interval=INTERVAL, switch_cost=SWITCH_COST, sizes=list(TRAIN_SIZES))), out)
            print(f'[full-l s{seed}] update {update} {time.time() - began:.0f}s DEV ratio {dev["dev_rel"]:.4f}', flush=True)
        history.append(row)
    save_json(ws.path('results', 'controller', f'full_l_history_seed{seed}.json'), history)
    return dict(best_dev_rel=best, checkpoint=str(out))


# ----------------------------------------------------------------------------- evaluation
def evaluate(ws: Workspace, policy: Controller, seed: int, n: int, budget: int = BUDGET) -> Dict[str, np.ndarray]:
    """Per-game AUC of Full-L and of every fixed primitive from uniform starts, and of
    M1 (Original Atlas start + fixed Optimistic) for normalisation."""
    a, b, roots = eval_games(ws, n)
    start, z = original_inputs(ws, f'evaluation_n{n}', a, b, seed)
    alpha = alphas(ws, n)
    uniform = torch.full((len(a), 2 * n), 1 / n).double().numpy()   # float32 uniform profile, as evaluated in the paper
    weights = lean.actor_weights(policy)
    allowed = np.ones(len(LIBRARY), dtype=np.bool_)
    full = []
    for x, y, zz, st in zip(a.numpy(), b.numpy(), z.double().numpy(), uniform):
        curve, _, _ = lean.controller_curve(np.ascontiguousarray(x, dtype=np.float64),
                                            np.ascontiguousarray(y.T, dtype=np.float64), st, zz, alpha, budget,
                                            allowed, OPT, True, weights)
        full.append(np.trapz(curve) / budget)
    out = dict(roots=roots, full_l=np.asarray(full))
    for j in range(len(LIBRARY)):
        out[f'fixed{j}'] = np.trapz(fixed_curves(a, b, uniform, alpha, j, budget), axis=1) / budget
    out['m1'] = np.trapz(fixed_curves(a, b, start.numpy().astype(np.float64), alpha, OPT, budget), axis=1) / budget
    return out
