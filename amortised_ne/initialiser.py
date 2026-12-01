"""The Atlas initialiser: frozen game context z(G) and an action-equivariant warm start.

``AtlasInitialiser`` holds the frozen recogniser (z, 12-d), a router that maps z to static
weights over the seven primitives, the action-equivariant encoder, and a shared action
head that scores every action from (h_action, z); a softmax per player gives the start.

The Original Atlas head is trained in two stages on 512 3x3 games (selection on 128):
  Stage A (``train_router``): from uniform starts, train only the router so that the
    static mixture sum_j w_j(z) Delta_j minimises the normalised mean gap over 200 updates.
  Stage B (``train_head``): freeze that router and train the encoder/head so that the
    same mixture, started from the learned profile, minimises the same objective.
The objective is mean_t Gap(theta_t) over t = 1..200, divided by max(Gap(uniform), 1e-3).
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import Tensor, nn

from amortised_ne.nets import Recognizer, SymmetryAwareGameEncoder, recogniser_state
from amortised_ne.solvers import BASE_STEPS, exploitability, gradients, project

# Order of the static mixture used only to train the initialiser head.
MIX_SOLVERS = ('gda', 'mirror_entropic', 'proximal_damped', 'averaging_anchoring',
               'extragradient', 'optimistic', 'fictitious_play')
HEAD_EPOCHS = 20
HEAD_LR = 1e-3
INFER_BATCH = 64


class AtlasInitialiser(nn.Module):
    """Frozen recogniser, static router and shared equivariant action head.

    stage: 'atlas' (uniform start, router trainable), 'warm' (router frozen and replaced by
    fixed Optimistic weights in ``outputs``) or 'full' (router frozen in Stage B).
    """

    def __init__(self, seed: int, stage: str = 'full', recogniser: Optional[dict] = None) -> None:
        super().__init__()
        self.stage = stage
        self.atlas = Recognizer(12)
        self.atlas.load_state_dict(recogniser if recogniser is not None else recogniser_state(seed))
        self.atlas.requires_grad_(False)
        self.atlas.eval()
        self.router = nn.Sequential(nn.Linear(12, 32), nn.Tanh(), nn.Linear(32, 7))
        nn.init.normal_(self.router[-1].weight, std=.001)
        nn.init.zeros_(self.router[-1].bias)
        self.encoder = SymmetryAwareGameEncoder(hidden_dim=32, output_activation='none')
        self.encoder.z_head.requires_grad_(False)
        self.encoder.global_mlp.requires_grad_(False)
        self.encoder.global_norm.requires_grad_(False)
        self.head = nn.Sequential(nn.Linear(44, 32), nn.Tanh(), nn.Linear(32, 1))
        nn.init.normal_(self.head[-1].weight, std=.001)
        nn.init.zeros_(self.head[-1].bias)
        if stage == 'atlas':
            self.encoder.requires_grad_(False)
            self.head.requires_grad_(False)
        if stage == 'warm':
            self.router.requires_grad_(False)

    def outputs(self, a: Tensor, b: Tensor, z: Optional[Tensor] = None) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return (z, router weights, x0, y0)."""
        if z is None:
            with torch.no_grad():
                z = self.atlas(a, b)
        w = self.router(z).softmax(-1)
        if self.stage == 'warm':
            w = torch.nn.functional.one_hot(torch.full((len(a),), 5), 7).to(a)
        x = torch.full_like(a[:, :, 0], 1 / a.shape[1])
        y = torch.full_like(b[:, 0, :], 1 / b.shape[2])
        if self.stage != 'atlas':
            h = self.encoder.encode(a, b)
            xx = torch.cat([h.row_features, z[:, None].expand(-1, a.shape[1], -1)], -1)
            yy = torch.cat([h.column_features, z[:, None].expand(-1, a.shape[2], -1)], -1)
            x, y = self.head(xx).squeeze(-1).softmax(-1), self.head(yy).squeeze(-1).softmax(-1)
        return z, w, x, y


def load_initialiser(path: str, seed: int, recogniser: Optional[dict] = None) -> AtlasInitialiser:
    """Initialiser checkpoint (Original or Refined Atlas) in evaluation mode, frozen."""
    model = AtlasInitialiser(seed, 'full', recogniser)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=False)['state_dict'])
    model.requires_grad_(False)
    model.eval()
    return model


@torch.no_grad()
def starts_and_context(model: AtlasInitialiser, a: Tensor, b: Tensor,
                       z: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
    """Warm-start profiles [G, n+m] and z [G, 12], computed in batches of 64 games."""
    starts, zs = [], []
    for lo in range(0, len(a), INFER_BATCH):
        zz = None if z is None else z[lo:lo + INFER_BATCH]
        zz, _, x, y = model.outputs(a[lo:lo + INFER_BATCH], b[lo:lo + INFER_BATCH], zz)
        starts.append(torch.cat((x, y), 1))
        zs.append(zz)
    return torch.cat(starts), torch.cat(zs)


# ----------------------------------------------------------------------------- mixture rollout
def _propose(name: str, a: Tensor, b: Tensor, x: Tensor, y: Tensor,
             state: Dict[str, Any]) -> Tuple[Tensor, Dict[str, Any]]:
    """Displacement of one primitive with its own private memory (default 3x3 steps)."""
    gx, gy = gradients(a, b, x, y)
    alpha = BASE_STEPS[name]
    nxt = dict(state)
    if name == 'gda':
        xx, yy = project(x + alpha * gx), project(y + alpha * gy)
    elif name == 'mirror_entropic':
        def mirror(s: Tensor, g: Tensor) -> Tensor:
            logits = alpha * g
            w = s * (logits - logits.amax(-1, keepdim=True)).exp()
            return w / w.sum(-1, keepdim=True).clamp_min(1e-12)
        xx, yy = mirror(x, gx), mirror(y, gy)
    elif name == 'proximal_damped':
        xx = project(.5 * x + .5 * project(x + alpha * gx))
        yy = project(.5 * y + .5 * project(y + alpha * gy))
    elif name == 'extragradient':
        hx, hy = project(x + alpha * gx), project(y + alpha * gy)
        ggx, ggy = gradients(a, b, hx, hy)
        xx, yy = project(x + alpha * ggx), project(y + alpha * ggy)
    elif name == 'optimistic':
        xx = project(x + alpha * (2 * gx - state.get('gx', torch.zeros_like(x))))
        yy = project(y + alpha * (2 * gy - state.get('gy', torch.zeros_like(y))))
        nxt.update(gx=gx, gy=gy)
    elif name == 'averaging_anchoring':
        ax = state.get('x', torch.full_like(x, 1 / x.shape[-1]))
        ay = state.get('y', torch.full_like(y, 1 / y.shape[-1]))
        t = state.get('t', 0)
        xx, yy = project(x + alpha * gx + .25 * (ax - x)), project(y + alpha * gy + .25 * (ay - y))
        nxt.update(x=(t * ax + xx) / (t + 1), y=(t * ay + yy) / (t + 1), t=t + 1)
    elif name == 'fictitious_play':
        ax, ay, t = state.get('x', x), state.get('y', y), state.get('t', 0)
        vx, vy = gradients(a, b, ax, ay)
        bx = torch.nn.functional.one_hot(vx.argmax(-1), x.shape[-1]).to(x)
        by = torch.nn.functional.one_hot(vy.argmax(-1), y.shape[-1]).to(y)
        xx, yy = (t * ax + bx) / (t + 1), (t * ay + by) / (t + 1)
        nxt.update(x=xx, y=yy, t=t + 1)
    else:
        raise KeyError(name)
    return torch.cat([xx - x, yy - y], -1), nxt


def mixture_rollout(a: Tensor, b: Tensor, x: Tensor, y: Tensor, weights: Tensor, steps: int = 200) -> Tensor:
    """Gap after each of `steps` static-mixture updates theta <- P(theta + sum_j w_j Delta_j)."""
    states: List[Dict[str, Any]] = [{} for _ in MIX_SOLVERS]
    theta = torch.cat([x, y], -1)
    n = a.shape[1]
    history = []
    for _ in range(steps):
        x, y = theta[:, :n], theta[:, n:]
        candidates = []
        for i, name in enumerate(MIX_SOLVERS):
            displacement, states[i] = _propose(name, a, b, x, y, states[i])
            candidates.append(displacement)
        prior = (weights[..., None] * torch.stack(candidates, 1)).sum(1)
        candidate = theta + prior + torch.zeros_like(theta)
        theta = torch.cat([project(candidate[:, :n]), project(candidate[:, n:])], -1)
        history.append(exploitability(a, b, theta[:, :n], theta[:, n:]))
    return torch.stack(history, 1)


def _batch_gap(model: AtlasInitialiser, a: Tensor, b: Tensor, z: Tensor) -> Tensor:
    _, w, x, y = model.outputs(a, b, z)
    return mixture_rollout(a, b, x, y, w)


@torch.no_grad()
def head_l200(model: AtlasInitialiser, a: Tensor, b: Tensor, z: Tensor) -> float:
    """Selection metric: mean over games of (mean gap + final gap) / 2 over 200 updates."""
    parts = [_batch_gap(model, a[lo:lo + INFER_BATCH], b[lo:lo + INFER_BATCH], z[lo:lo + INFER_BATCH]).numpy()
             for lo in range(0, len(a), INFER_BATCH)]
    g = np.concatenate(parts).astype(float)
    return float((.5 * (g.mean(1) + g[:, -1])).mean())


def _train_stage(model: AtlasInitialiser, a: Tensor, b: Tensor, train: np.ndarray, dev: np.ndarray,
                 seed: int, log: bool = True) -> Dict[str, Any]:
    """Shared loop of both stages: Adam 1e-3, 8 batches per epoch, clip 1, DEV L200 selection."""
    with torch.no_grad():
        z = torch.cat([model.atlas(a[i:i + INFER_BATCH], b[i:i + INFER_BATCH]) for i in range(0, len(a), INFER_BATCH)])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=HEAD_LR)
    rng = np.random.default_rng(seed)
    best, best_state, best_epoch, history = float('inf'), None, -1, []
    began = time.time()
    for epoch in range(HEAD_EPOCHS + 1):
        if epoch:
            for ids in np.array_split(rng.permutation(train), 8):
                opt.zero_grad(set_to_none=True)
                ix = torch.as_tensor(ids)
                gap = _batch_gap(model, a[ix], b[ix], z[ix])
                uniform = torch.full((len(ix), a.shape[1]), 1 / a.shape[1])
                denominator = exploitability(a[ix], b[ix], uniform, uniform).detach().clamp_min(.001)
                loss = (gap.mean(1) / denominator).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                opt.step()
        dev_l200 = head_l200(model, a[torch.as_tensor(dev)], b[torch.as_tensor(dev)], z[torch.as_tensor(dev)])
        history.append(dict(epoch=epoch, dev_L200=dev_l200, seconds=time.time() - began))
        if dev_l200 < best:
            best, best_epoch = dev_l200, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if log:
            print(f'epoch {epoch:2d}  DEV L200 {dev_l200:.6f}', flush=True)
    return dict(state_dict=best_state, epoch=best_epoch, dev_L200=best, history=history)


def train_router(seed: int, a: Tensor, b: Tensor, train: np.ndarray, dev: np.ndarray) -> Dict[str, Any]:
    """Stage A: router weights for the static mixture, from uniform starts."""
    torch.manual_seed(seed)
    model = AtlasInitialiser(seed, 'atlas')
    return _train_stage(model, a, b, train, dev, seed)


def train_head(seed: int, router_state: Dict[str, Tensor], a: Tensor, b: Tensor, train: np.ndarray,
               dev: np.ndarray) -> Dict[str, Any]:
    """Stage B: encoder and action head under the frozen Stage-A router; starts exactly uniform."""
    torch.manual_seed(seed)
    model = AtlasInitialiser(seed, 'full')
    state = model.state_dict()
    for k in state:
        if k.startswith(('atlas.', 'router.')):
            state[k] = router_state[k]
    model.load_state_dict(state)
    nn.init.zeros_(model.head[-1].weight)
    nn.init.zeros_(model.head[-1].bias)
    model.router.requires_grad_(False)
    return _train_stage(model, a, b, train, dev, seed)
