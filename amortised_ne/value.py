"""Controller-aware refinement of the initialiser through a local value model (paper Sec. 4.3).

1. replay: around each Original Atlas start draw 8 Gaussian logit perturbations
   (sigma in {0.25, 0.5, 1} times the per-player logit std, cycled over games and
   perturbations) and roll out the frozen Full controller from all 9 starts at C = 200;
   the target is J = AUC / s + 0.01 * N_switch, where s is the mean TRAIN AUC of
   Original Atlas + Optimistic for that size and seed.
2. value: fit J_hat(z, size, E(theta0)) with an MLP 45 -> 128 -> 128 -> 1 (Tanh), loss =
   standardised MSE + within-game pairwise ranking loss, early stopping on DEV.
3. refine: with controller and value model frozen, update only the action encoder/head
   (9,985 parameters) to minimise J_hat + beta * KL(theta_psi || theta_psi0).
   The paper's configuration is beta = 0.1, learning rate 3e-4, 24 epochs, batches of 64
   games; the epoch is selected per seed by real frozen-controller rollouts on DEV.
No gradient passes through the controller or a solver trajectory.
"""
from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import numpy as np
import torch
from torch import Tensor, nn

from amortised_ne.controller import Controller, run_controller
from amortised_ne.initialiser import INFER_BATCH, AtlasInitialiser, load_initialiser
from amortised_ne.pipeline import BUDGET, SIZES, Pool, Workspace, save_json
from amortised_ne.solvers import OPT, exploitability, gradients

SIGMAS = (0.25, 0.5, 1.0)
POINTS = 9                       # the original start plus 8 perturbations
ROOT_SEED = 20261009
SPLIT_CODE = {'train': 1, 'dev': 2}
TRAINABLE_PREFIXES = ('encoder.cell_mlp.', 'encoder.message_mlp.', 'encoder.update_mlp.',
                      'encoder.action_norm.', 'head.')
TRAINABLE_PARAMETERS = 9985
VALUE_CFG = dict(hidden=128, lr=1e-3, batch_games=256, max_epochs=300, patience=30, tie_tolerance=1e-12,
                 log_gap_eps=1e-4)
REFINE_CFG = dict(beta=0.1, lr=3e-4, epochs=24, batches_per_size=64, clip=1.0, seed=20261108)


# ----------------------------------------------------------------------------- objective
def objective_scale(ws: Workspace, n: int, seed: int) -> float:
    return Pool(ws, 'train', n, seed).scale


@torch.no_grad()
def full_objective(policy: Controller, cfg: Dict[str, Any], a: Tensor, b: Tensor, start: Tensor, z: Tensor,
                   multipliers: Dict[str, float], scale: float) -> Dict[str, np.ndarray]:
    """Deterministic frozen-Full rollout and J = AUC / scale + switch_cost * N_switch."""
    res = run_controller(policy, a, b, start.detach(), z, BUDGET, multipliers, cfg['interval'])
    auc = res['auc'].astype(np.float64)
    switches = res['switches'].astype(np.int64)
    return dict(J=auc / scale + float(cfg['switch_cost']) * switches, auc=auc, switches=switches,
                initial_gap=res['curve'][:, 0].astype(np.float64))


# ----------------------------------------------------------------------------- features
def _stats(v: Tensor) -> Tensor:
    return torch.stack((v.mean(1), v.amin(1), v.amax(1), v.square().mean(1).sqrt()), 1)


def start_features(theta: Tensor, a: Tensor, b: Tensor, eps: float = VALUE_CFG['log_gap_eps']) -> Tensor:
    """E(theta0), 30-d: per player strategy/payoff/regret statistics, expected payoff and best
    unilateral improvement; then the initial gap and log(gap + 1e-4)."""
    n = a.shape[1]
    x, y = theta[:, :n], theta[:, n:]
    u, w = gradients(a, b, x, y)
    parts = []
    for s, pay in ((x, u), (y, w)):
        value = (s * pay).sum(1, keepdim=True)
        regret = pay - value
        parts += [_stats(s), _stats(pay), _stats(regret), value, torch.relu(pay.amax(1, keepdim=True) - value)]
    gap = exploitability(a, b, x, y)[:, None]
    return torch.cat(parts + [gap, (gap + eps).log()], 1)


def value_inputs(z: Tensor, n: int, theta: Tensor, a: Tensor, b: Tensor) -> Tensor:
    """[z (12), size one-hot (3), E(theta0) (30)]."""
    onehot = torch.zeros(len(theta), len(SIZES))
    onehot[:, SIZES.index(n)] = 1
    return torch.cat((z.to(theta), onehot.to(theta), start_features(theta, a, b)), 1)


INPUT_DIM = 12 + len(SIZES) + 30


class ValueModel(nn.Module):
    """Two Tanh hidden layers of width 128 with frozen input/output standardisation."""

    def __init__(self, mu: Tensor, sd: Tensor, j_mu: float, j_sd: float, hidden: int = VALUE_CFG['hidden']) -> None:
        super().__init__()
        self.register_buffer('mu', mu.float().clone())
        self.register_buffer('sd', sd.float().clamp_min(1e-6).clone())
        self.register_buffer('j_mu', torch.tensor(float(j_mu)))
        self.register_buffer('j_sd', torch.tensor(float(j_sd)))
        self.net = nn.Sequential(nn.Linear(len(mu), hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, 1))

    def forward(self, inputs: Tensor) -> Tensor:
        return self.j_mu + self.j_sd * self.net((inputs - self.mu) / self.sd).squeeze(1)


def load_value(path: str) -> ValueModel:
    ck = torch.load(path, map_location='cpu', weights_only=False)
    model = ValueModel(ck['mu'], ck['sd'], ck['j_mu'], ck['j_sd'])
    model.load_state_dict(ck['state_dict'])
    model.requires_grad_(False)
    model.eval()
    return model


def pair_loss(v: Tensor, j: Tensor, tau: float, tol: float = VALUE_CFG['tie_tolerance']) -> Tensor:
    """Logistic pairwise ranking loss within each game; v and j are [games, starts]."""
    dv = v[:, :, None] - v[:, None, :]
    dj = j[:, :, None] - j[:, None, :]
    upper = torch.triu(torch.ones(v.shape[1], v.shape[1], dtype=torch.bool), 1)
    mask = upper[None] & (dj.abs() > tol)
    if not mask.any():
        return v.sum() * 0
    return nn.functional.softplus(-torch.sign(dj[mask]) * dv[mask] / tau).mean()


def kl_players(theta: Tensor, old: Tensor, n: int) -> Tensor:
    """KL(new || old) per game, summed over the two players."""
    out = 0
    for sl in (slice(0, n), slice(n, None)):
        p, q = theta[:, sl], old[:, sl]
        out = out + (p * (p.clamp_min(1e-30).log() - q.clamp_min(1e-30).log())).sum(1)
    return out


# ----------------------------------------------------------------------------- 1. replay
@torch.no_grad()
def warm_logits(model: AtlasInitialiser, a: Tensor, b: Tensor, z: Tensor) -> Tuple[Tensor, Tensor]:
    """Pre-softmax start logits per player, batches of 64 games."""
    lx, ly = [], []
    for lo in range(0, len(a), INFER_BATCH):
        aa, bb, zz = a[lo:lo + INFER_BATCH], b[lo:lo + INFER_BATCH], z[lo:lo + INFER_BATCH]
        h = model.encoder.encode(aa, bb)
        lx.append(model.head(torch.cat([h.row_features, zz[:, None].expand(-1, aa.shape[1], -1)], -1)).squeeze(-1))
        ly.append(model.head(torch.cat([h.column_features, zz[:, None].expand(-1, aa.shape[2], -1)], -1)).squeeze(-1))
    return torch.cat(lx), torch.cat(ly)


def point_seed(seed: int, split: str, n: int, game: int, k: int) -> int:
    ss = np.random.SeedSequence([ROOT_SEED, seed, SPLIT_CODE[split], n, game, k])
    return int(ss.generate_state(1, dtype=np.uint64)[0])


@torch.no_grad()
def replay(ws: Workspace, policy: Controller, cfg: Dict[str, Any], seed: int, split: str, n: int) -> Dict[str, np.ndarray]:
    """Nine starts per game (original + 8 logit perturbations) rolled out by the frozen controller."""
    path = ws.path('cache', 'replay', f'seed{seed}_{split}_n{n}.npz')
    if path.exists():
        with np.load(path) as raw:
            return {k: raw[k].copy() for k in raw.files}
    model = load_initialiser(str(ws.initialiser_checkpoint('original', seed)), seed)
    a, b, start, z = ws.warm(split, n, seed)
    lx, ly = warm_logits(model, a, b, z)
    assert torch.equal(torch.cat((lx.softmax(-1), ly.softmax(-1)), 1), start)
    games, m = len(a), a.shape[2]
    logits = np.zeros((games, POINTS, n + m), np.float32)
    logits[:, 0, :n], logits[:, 0, n:] = lx.numpy(), ly.numpy()
    lx64, ly64 = lx.double().numpy(), ly.double().numpy()
    sx, sy = lx64.std(1), ly64.std(1)
    for g in range(games):
        for k in range(1, POINTS):
            sig = SIGMAS[(g + k - 1) % len(SIGMAS)]
            eps = np.random.default_rng(point_seed(seed, split, n, g, k)).standard_normal(n + m)
            logits[g, k, :n] = lx64[g] + sig * sx[g] * eps[:n]
            logits[g, k, n:] = ly64[g] + sig * sy[g] * eps[n:]
    flat = torch.tensor(logits.reshape(games * POINTS, n + m))
    theta = torch.cat((flat[:, :n].softmax(-1), flat[:, n:].softmax(-1)), 1)
    rep = lambda t: t.repeat_interleave(POINTS, 0)  # noqa: E731
    r = full_objective(policy, cfg, rep(a), rep(b), theta, rep(z), ws.step_multipliers()[n],
                       objective_scale(ws, n, seed))
    out = dict(theta0=theta.view(games, POINTS, -1).numpy(), J=r['J'].reshape(games, POINTS),
               auc=r['auc'].reshape(games, POINTS), initial_gap=r['initial_gap'].reshape(games, POINTS))
    np.savez_compressed(path, **out)
    return out


# ----------------------------------------------------------------------------- 2. value model
@torch.no_grad()
def replay_inputs(ws: Workspace, policy: Controller, cfg: Dict[str, Any], seed: int, split: str) -> Dict[str, Tensor]:
    xs, js = [], []
    for n in SIZES:
        r = replay(ws, policy, cfg, seed, split, n)
        a, b, _, z = ws.warm(split, n, seed)
        games = len(a)
        theta = torch.tensor(r['theta0']).view(games * POINTS, -1)
        rep = lambda t: t.repeat_interleave(POINTS, 0)  # noqa: E731
        xs.append(value_inputs(rep(z), n, theta, rep(a), rep(b)).view(games, POINTS, -1))
        js.append(torch.tensor(r['J']))
    return dict(x=torch.cat(xs).float(), J=torch.cat(js).float())


def value_loss(model: ValueModel, x: Tensor, j: Tensor, tau: float) -> Tensor:
    v = model(x.reshape(-1, x.shape[-1])).view(j.shape)
    return (v - j).square().mean() / model.j_sd ** 2 + pair_loss(v, j, tau)


def train_value(ws: Workspace, policy: Controller, cfg: Dict[str, Any], seed: int) -> Dict[str, Any]:
    """Fit the value model on TRAIN replays; keep the epoch with the lowest DEV loss."""
    tr, dv = replay_inputs(ws, policy, cfg, seed, 'train'), replay_inputs(ws, policy, cfg, seed, 'dev')
    torch.manual_seed(ROOT_SEED + seed)
    rng = np.random.default_rng(ROOT_SEED + seed)
    flat = tr['x'].reshape(-1, INPUT_DIM).double()
    mu, sd = flat.mean(0), flat.std(0, unbiased=False)
    j_mu, j_sd = float(tr['J'].double().mean()), float(tr['J'].double().std(unbiased=False))
    tau = float(np.median(tr['J'].double().std(1, unbiased=False).numpy()))
    model = ValueModel(mu, sd, j_mu, j_sd)
    opt = torch.optim.Adam(model.parameters(), lr=VALUE_CFG['lr'])
    best, bad, best_epoch, history = float('inf'), 0, -1, []
    path = ws.path('models', 'value', f'value_seed{seed}.pt')
    for epoch in range(VALUE_CFG['max_epochs'] + 1):
        if epoch:
            perm = rng.permutation(len(tr['J']))
            for ids in np.array_split(perm, int(np.ceil(len(perm) / VALUE_CFG['batch_games']))):
                loss = value_loss(model, tr['x'][ids], tr['J'][ids], tau)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        with torch.no_grad():
            dev_loss = float(value_loss(model, dv['x'], dv['J'], tau))
        history.append(dict(epoch=epoch, dev_loss=dev_loss))
        if dev_loss < best:
            best, bad, best_epoch = dev_loss, 0, epoch
            torch.save(dict(state_dict=model.state_dict(), mu=mu.float(), sd=sd.float(), j_mu=j_mu, j_sd=j_sd,
                            tau=tau, epoch=epoch), path)
        elif epoch:
            bad += 1
        if bad >= VALUE_CFG['patience']:
            break
    print(f'[value s{seed}] best epoch {best_epoch}, DEV loss {best:.5f}', flush=True)
    return dict(best_epoch=best_epoch, dev_loss=best, history=history, checkpoint=str(path))


# ----------------------------------------------------------------------------- 3. refinement
@torch.no_grad()
def dev_ratio(model: AtlasInitialiser, policy: Controller, cfg: Dict[str, Any], ws: Workspace,
              seed: int) -> Dict[str, Any]:
    """Real frozen-controller rollouts from the current head on DEV; mean over sizes of AUC / AUC(M1)."""
    out = {}
    for n in SIZES:
        a, b, _, z = ws.warm('dev', n, seed)
        theta = torch.cat([torch.cat(model.outputs(a[lo:lo + INFER_BATCH], b[lo:lo + INFER_BATCH],
                                                   z[lo:lo + INFER_BATCH])[2:], 1)
                           for lo in range(0, len(a), INFER_BATCH)])
        r = full_objective(policy, cfg, a, b, theta, z, ws.step_multipliers()[n], objective_scale(ws, n, seed))
        m1 = ws.reference('dev', n, seed)['auc'][:, OPT].astype(float)
        out[str(n)] = dict(ratio=float(r['auc'].mean() / m1.mean()), initial_gap=float(r['initial_gap'].mean()))
    out['ratio'] = float(np.mean([out[str(n)]['ratio'] for n in SIZES]))
    return out


def refine(ws: Workspace, policy: Controller, cfg: Dict[str, Any], value: ValueModel, seed: int,
           beta: float = REFINE_CFG['beta'], lr: float = REFINE_CFG['lr'],
           epochs: int = REFINE_CFG['epochs']) -> Dict[str, Any]:
    """Value-guided fine-tuning of the action encoder/head; returns the selected epoch."""
    torch.set_num_threads(1)
    train = {n: ws.warm('train', n, seed) for n in SIZES}
    torch.manual_seed(REFINE_CFG['seed'] + seed)
    rng = np.random.default_rng(REFINE_CFG['seed'] + seed)
    model = load_initialiser(str(ws.initialiser_checkpoint('original', seed)), seed)
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith(TRAINABLE_PREFIXES))
    params = [p for p in model.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params) == TRAINABLE_PARAMETERS
    opt = torch.optim.Adam(params, lr=lr)
    path = ws.initialiser_checkpoint('refined', seed)
    best, history, began = float('inf'), [], time.time()
    for epoch in range(epochs + 1):
        if epoch:
            batches = [(n, ids) for n in SIZES
                       for ids in np.array_split(rng.permutation(len(train[n][0])), REFINE_CFG['batches_per_size'])]
            for i in rng.permutation(len(batches)):
                n, ids = batches[i]
                a, b, start, z = train[n]
                _, _, x, y = model.outputs(a[ids], b[ids], z[ids])
                theta = torch.cat((x, y), 1)
                v = value(value_inputs(z[ids], n, theta, a[ids], b[ids]))
                kl = kl_players(theta, start[ids], n)
                loss = (v + beta * kl).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, REFINE_CFG['clip'], error_if_nonfinite=True)
                opt.step()
        metrics = dev_ratio(model, policy, cfg, ws, seed)
        history.append(dict(epoch=epoch, dev=metrics, seconds=time.time() - began))
        if metrics['ratio'] < best:
            best = metrics['ratio']
            torch.save(dict(state_dict=model.state_dict(), epoch=epoch, dev=metrics,
                            config=dict(beta=beta, lr=lr, epochs=epochs)), path)
        print(f'[refine s{seed}] epoch {epoch} DEV ratio {metrics["ratio"]:.4f}', flush=True)
    save_json(ws.path('results', 'refine', f'history_seed{seed}.json'), history)
    return dict(best_dev_ratio=best, checkpoint=str(path))
