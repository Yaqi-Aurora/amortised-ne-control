"""Seven stateful solver primitives on one shared trajectory, with an operator-call clock.

``SwitchEnv`` runs a batch of independent solves. Every transition executes exactly one
update of the active primitive; extragradient costs two operator calls, the others one.
Primitive memories (Optimistic's previous gradient, the Anchoring average and the
update counter used by fictitious play) persist across switches and are maintained
from quantities the realised trajectory already computed, so switching never adds
operator calls. The Nash gap is measured offline for the AUC and never reaches the
controller.

Primitive updates (P = Euclidean projection onto each simplex, g = (A y, B^T x)):
  Optimistic   P[theta + eta (2 g - g_prev)]
  EG           v = P(theta + eta g), theta+ = P[theta + eta g(v)]
  FP           P[theta + (BR(theta) - theta) / (k + 1)]
  GDA          P(theta + eta g)
  Mirror       s_a+ proportional to s_a exp(eta g_a), per player
  Damped proj. P[.5 theta + .5 P(theta + eta g)]   (named 'proximal_damped')
  Anchoring    P[theta + eta g + .25 (h - theta)]
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

LIBRARY = ('optimistic', 'extragradient', 'fictitious_play', 'gda',
           'mirror_entropic', 'proximal_damped', 'averaging_anchoring')
COSTS = (1, 2, 1, 1, 1, 1, 1)
OPT, EG, FP, GDA, MIRROR, PROX, ANCHOR = range(len(LIBRARY))
N_SCALARS = 8
# Base step sizes; the per-size multipliers selected on TRAIN multiply these.
BASE_STEPS = {'gda': 1.5, 'mirror_entropic': 5.0, 'proximal_damped': 5.0, 'averaging_anchoring': 1.5,
              'extragradient': 1.0, 'optimistic': 0.5, 'fictitious_play': 1.0}


def project(v: Tensor) -> Tensor:
    """Euclidean projection of the last axis onto the probability simplex."""
    ordered = v.sort(dim=-1, descending=True).values
    cumulative = ordered.cumsum(-1) - 1
    ranks = torch.arange(1, v.shape[-1] + 1, device=v.device, dtype=v.dtype)
    rho = (ordered > cumulative / ranks).sum(-1, keepdim=True).clamp_min(1)
    threshold = cumulative.gather(-1, rho - 1) / rho
    return (v - threshold).clamp_min(0)


def gradients(a: Tensor, b: Tensor, x: Tensor, y: Tensor) -> Tuple[Tensor, Tensor]:
    """One operator call: each player's payoff vector (A y, B^T x)."""
    return (a @ y.unsqueeze(-1)).squeeze(-1), (b.transpose(-1, -2) @ x.unsqueeze(-1)).squeeze(-1)


def exploitability(a: Tensor, b: Tensor, x: Tensor, y: Tensor) -> Tensor:
    """Nash gap of (x, y) for each game in the batch."""
    row = torch.bmm(a, y.unsqueeze(2)).squeeze(2)
    col = torch.bmm(b.transpose(1, 2), x.unsqueeze(2)).squeeze(2)
    return (F.relu(row.max(dim=1).values - torch.sum(x * row, dim=1))
            + F.relu(col.max(dim=1).values - torch.sum(y * col, dim=1)))


def step_sizes(multipliers: Optional[Dict[str, float]] = None) -> List[float]:
    mult = multipliers or {}
    return [BASE_STEPS[name] * float(mult.get(name, 1.)) for name in LIBRARY]


def pooled(v: Tensor, n: int) -> Tensor:
    """Permutation-invariant, size-independent summary of a joint vector."""
    summaries = []
    for q in (v[:, :n], v[:, n:]):
        summaries.append(torch.stack((q.mean(1), q.amin(1), q.amax(1), q.square().mean(1).sqrt()), 1))
    left, right = summaries
    return torch.cat(((left + right) / 2, (left - right).abs()), 1)


def observation_dim(privileged: bool = False) -> int:
    """Actor observation width (59); the training-only critic adds 70 proposal features."""
    base = 12 + 4 * 8 + len(LIBRARY) + N_SCALARS
    if privileged:
        base += 9 * len(LIBRARY) + len(LIBRARY)
    return base


class SwitchEnv:
    """Batched independent solves; one shared realised trajectory per game.

    Args:
      a, b: payoffs [G, n, m]; start: initial profiles [G, n+m]; z: frozen game context [G, 12].
      budget: operator-call budget C. multipliers: per-primitive step multipliers.
      switch_cost: reward penalty per switch. interval: calls between controller decisions.
      reference: optional [G, C+1] fixed-Optimistic gap curve; its area is added back to the
        reward so that never switching scores zero (variance reduction for PPO).
      initial: primitive active before the first decision (not counted as a switch).
      no_z: zero the game context in observations.
    """

    def __init__(self, a: Tensor, b: Tensor, start: Tensor, z: Tensor, budget: int = 200,
                 multipliers: Optional[Dict[str, float]] = None, switch_cost: float = 0., interval: int = 1,
                 reference: Optional[Tensor] = None, initial: int = OPT, no_z: bool = False) -> None:
        self.a, self.b, self.start = a, b, start
        self.z = torch.zeros_like(z) if no_z else z
        self.n, self.size = a.shape[1], len(a)
        self.budget, self.switch_cost, self.interval = budget, switch_cost, max(1, interval)
        self.alpha = step_sizes(multipliers)
        self.reference = reference
        self.reset(initial)

    # ------------------------------------------------------------------ state
    def reset(self, initial: int = OPT) -> None:
        th = self.start.clone()
        self.theta = th
        self.prev_grad = torch.zeros_like(th)
        m = th.shape[1] - self.n
        self.anchor = torch.cat((torch.full_like(th[:, :self.n], 1 / self.n),
                                 torch.full_like(th[:, self.n:], 1 / m)), 1)
        self.prev_delta = torch.zeros_like(th)
        self.prev_move = th.new_zeros(self.size)
        self.alignment = th.new_zeros(self.size)
        self.trend = th.new_zeros(self.size)
        self.oscillation = th.new_zeros(self.size)
        zeros = torch.zeros(self.size, dtype=torch.long)
        self.calls, self.updates, self.dwell = zeros.clone(), zeros.clone(), zeros.clone()
        self.switches, self.last_decision = zeros.clone(), torch.full_like(zeros, -10 ** 9)
        self.active = torch.full_like(zeros, initial)
        self.done = torch.zeros(self.size, dtype=torch.bool)
        self.operator_calls, self.privileged_calls = zeros.clone(), zeros.clone()
        self.usage_calls = torch.zeros(self.size, len(LIBRARY), dtype=torch.long)
        self.switch_events: List[Tuple[int, int, int, int, int]] = []
        self.gap = self.measure(th, torch.arange(self.size))
        self.curve = self.gap[:, None].expand(-1, self.budget + 1).clone()
        self.realised = torch.zeros_like(self.curve, dtype=torch.bool)
        self.realised[:, 0] = True

    def measure(self, theta: Tensor, ids: Tensor) -> Tensor:
        """Offline Nash gap (evaluation only)."""
        return exploitability(self.a[ids], self.b[ids], theta[:, :self.n], theta[:, self.n:])

    def operator(self, theta: Tensor, ids: Tensor, privileged: bool = False) -> Tensor:
        (self.privileged_calls if privileged else self.operator_calls)[ids] += 1
        return torch.cat(gradients(self.a[ids], self.b[ids], theta[:, :self.n], theta[:, self.n:]), 1)

    def _project(self, theta: Tensor) -> Tensor:
        return torch.cat((project(theta[:, :self.n]), project(theta[:, self.n:])), 1)

    def _candidate(self, j: int, ids: Tensor, g: Tensor, privileged: bool = False) -> Tensor:
        """Update of primitive j from the shared iterate (does not change any state)."""
        q, alpha = self.theta[ids], self.alpha[j]
        if j == OPT:
            return self._project(q + alpha * (2 * g - self.prev_grad[ids]))
        if j == EG:
            predictor = self._project(q + alpha * g)
            return self._project(q + alpha * self.operator(predictor, ids, privileged))
        if j == FP:
            n = self.n
            br = torch.cat((F.one_hot(g[:, :n].argmax(1), n),
                            F.one_hot(g[:, n:].argmax(1), q.shape[1] - n)), 1).to(q)
            eta = 1. / (self.updates[ids].to(q) + 1.)
            return self._project(q + eta[:, None] * (br - q))
        if j == GDA:
            return self._project(q + alpha * g)
        if j == MIRROR:
            out = []
            for s, gg in ((q[:, :self.n], g[:, :self.n]), (q[:, self.n:], g[:, self.n:])):
                logits = alpha * gg
                v = s * (logits - logits.amax(1, keepdim=True)).exp()
                out.append(v / v.sum(1, keepdim=True).clamp_min(1e-12))
            return torch.cat(out, 1)
        if j == PROX:
            return self._project(.5 * q + .5 * self._project(q + alpha * g))
        if j == ANCHOR:
            return self._project(q + alpha * g + .25 * (self.anchor[ids] - q))
        raise ValueError(j)

    # ------------------------------------------------------------ interfaces
    def decision_due(self) -> Tensor:
        """The controller acts at call 0 and whenever `interval` calls have elapsed."""
        return ~self.done & (self.calls - self.last_decision >= self.interval)

    def legal_targets(self) -> Tensor:
        """Primitives whose update still fits in the remaining budget."""
        return (torch.tensor(COSTS)[None] <= (self.budget - self.calls)[:, None]) & ~self.done[:, None]

    def observe(self) -> Tensor:
        """Deployable 59-d observation: cached realised quantities only (no gap)."""
        scalars = torch.stack((self.calls / self.budget, self.updates / self.budget,
                               self.dwell / self.budget, (1 + self.switches).log(),
                               self.prev_move, self.alignment, self.trend, self.oscillation), 1)
        return torch.cat((self.z, pooled(self.theta, self.n), pooled(self.prev_grad, self.n),
                          pooled(self.anchor, self.n), pooled(self.prev_delta, self.n),
                          F.one_hot(self.active, len(LIBRARY)).to(self.theta), scalars), 1)

    def privileged(self) -> Tensor:
        """Training-only critic input: one-step proposals of every primitive and their costs."""
        ids = torch.arange(self.size)
        g = self.operator(self.theta, ids, privileged=True)
        feats = []
        for j in range(len(LIBRARY)):
            d = self._candidate(j, ids, g, privileged=True) - self.theta
            feats.append(torch.cat((pooled(d, self.n), d.norm(dim=1, keepdim=True)), 1))
        feats.append(self.theta.new_tensor(COSTS)[None].expand(self.size, -1))
        return torch.cat(feats, 1)

    def reference_area(self, c0: Tensor, c1: Tensor) -> Tensor:
        """Budget-normalised trapezoid area of the fixed-Optimistic reference on [c0, c1]."""
        if self.reference is None:
            return torch.zeros(self.size, dtype=self.theta.dtype)
        r = self.reference
        seg = (r[:, :-1] + r[:, 1:]) / 2
        cum = torch.cat((torch.zeros_like(seg[:, :1]), seg.cumsum(1)), 1)
        return (cum.gather(1, c1[:, None]) - cum.gather(1, c0[:, None])).squeeze(1) / self.budget

    def step(self, gate: Tensor, target: Tensor, decided: Optional[Tensor] = None) -> Tensor:
        """Apply Stay (gate 0) or Switch to `target` (gate 1), run one update, return reward.

        Only games in `decided` take a decision; the others continue their active primitive.
        """
        decided = ~self.done if decided is None else decided & ~self.done
        switch = gate.bool() & decided
        if (switch & (target == self.active)).any():
            raise ValueError('Switch target must differ from the active primitive')
        self.last_decision = torch.where(decided, self.calls, self.last_decision)
        chosen = torch.where(switch, target, self.active)
        cost = torch.tensor(COSTS)[chosen]
        valid = ~self.done & (self.calls + cost <= self.budget)
        reward = self.theta.new_zeros(self.size)
        stop = ~self.done & ~valid  # unaffordable update: hold the last state to the end
        if stop.any():
            full = torch.full_like(self.calls, self.budget)
            reward[stop] = (-(self.budget - self.calls[stop]) * self.gap[stop] / self.budget
                            + self.reference_area(self.calls, full)[stop])
            for row in stop.nonzero().flatten().tolist():
                self.curve[row, self.calls[row] + 1:] = self.gap[row]
                self.realised[row, self.calls[row] + 1:] = True
            self.done |= stop
        ids = valid.nonzero().flatten()
        if len(ids):
            old, old_calls = self.theta[ids].clone(), self.calls[ids].clone()
            g = self.operator(old, ids)
            nxt = old.clone()
            anchor_candidate = self._candidate(ANCHOR, ids, g)
            for j in range(len(LIBRARY)):
                local = (chosen[ids] == j).nonzero().flatten()
                if len(local):
                    nxt[local] = (anchor_candidate[local] if j == ANCHOR
                                  else self._candidate(j, ids[local], g[local]))
            new_gap = self.measure(nxt, ids)
            dc = cost[ids]
            reward[ids] = (-dc * (self.gap[ids] + new_gap) / (2 * self.budget)
                           - self.switch_cost * switch[ids].to(reward)
                           + self.reference_area(self.calls, (self.calls + cost).clamp(max=self.budget))[ids])
            for k in (1, 2):  # linear interpolation inside a two-call extragradient update
                take = dc >= k
                rows = ids[take]
                self.curve[rows, old_calls[take] + k] = (self.gap[rows]
                                                         + (new_gap[take] - self.gap[rows]) * k / dc[take])
            for row in ids[switch[ids]].tolist():
                self.switch_events.append((row, int(self.calls[row]), int(self.active[row]),
                                           int(chosen[row]), int(self.dwell[row])))
            # Persistent memories, updated from the realised origin without extra calls.
            count = self.updates[ids, None].to(old)
            self.anchor[ids] = (count * self.anchor[ids] + anchor_candidate) / (count + 1)
            self.prev_grad[ids] = g
            delta = nxt - old
            move = delta.norm(dim=1)
            align = (delta * self.prev_delta[ids]).sum(1) / (move * self.prev_delta[ids].norm(dim=1)).clamp_min(1e-12)
            self.trend[ids] = ((move + 1e-9) / (self.prev_move[ids] + 1e-9)).log().clamp(-5, 5)
            self.oscillation[ids] = .8 * self.oscillation[ids] + .2 * (align < 0).to(old)
            self.alignment[ids], self.prev_move[ids], self.prev_delta[ids] = align, move, delta
            self.dwell[ids] = torch.where(switch[ids], 1, self.dwell[ids] + 1)
            self.switches[ids] += switch[ids].long()
            self.theta[ids], self.gap[ids] = nxt, new_gap
            self.calls[ids] += dc
            self.realised[ids, self.calls[ids]] = True
            self.updates[ids] += 1
            self.active[ids] = chosen[ids]
            self.usage_calls[ids, chosen[ids]] += dc
            self.done |= self.calls >= self.budget
        return reward

    def result(self) -> Dict[str, Any]:
        """Per-game gap curve on the call grid, AUC (trapezoid / C) and switching record."""
        curve = self.curve
        return {'curve': curve.numpy(), 'auc': (torch.trapezoid(curve, dim=1) / self.budget).numpy(),
                'realised': self.realised.numpy(), 'terminal': self.gap.numpy(),
                'calls': self.calls.numpy(), 'operator_calls': self.operator_calls.numpy(),
                'switches': self.switches.numpy(), 'usage_calls': self.usage_calls.numpy(),
                'events': list(self.switch_events)}


@torch.no_grad()
def run_fixed(a: Tensor, b: Tensor, start: Tensor, z: Tensor, solver: int, budget: int,
              multipliers: Optional[Dict[str, float]] = None, env_class: type = SwitchEnv,
              **kwargs: Any) -> Dict[str, Any]:
    """A fixed primitive is the never-switch policy that starts with that primitive."""
    env = env_class(a, b, start, z, budget, multipliers, initial=solver, **kwargs)
    while not env.done.all():
        env.step(torch.zeros(env.size, dtype=torch.long), env.active, torch.zeros(env.size, dtype=torch.bool))
    return env.result()
