"""State-dependent solver controller: Stay/Switch gate, conditional router, privileged critic.

The actor sees the 59-d deployable observation. A gate chooses Stay or Switch; on Switch a
router picks a new primitive (the active one and unaffordable ones are masked). The critic
additionally sees one-step proposals of every primitive during training only.

Training: behavioural cloning from rolling-oracle labels, then PPO on decision epochs
(rewards between decisions are summed into the earlier decision, gamma = 1, GAE 0.95).
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from amortised_ne.solvers import LIBRARY, SwitchEnv

ACTOR_MODULES = {'fc1_sw_a', 'fc2_sw_a', 'sw_actions', 'fc1_sub_a', 'fc2_sub_a', 'actions'}


class _GateRouterValueNet(nn.Module):
    """Three Tanh MLP branches (value, gate, router); layer names follow LICRA."""

    def __init__(self, state_size: int, num_actions: int) -> None:
        super().__init__()
        self.fc1_v = nn.Linear(state_size, 64)
        self.fc2_v = nn.Linear(64, 64)
        self.fc1_sw_a = nn.Linear(state_size, 64)
        self.fc2_sw_a = nn.Linear(64, 64)
        self.fc1_sub_a = nn.Linear(state_size, 64)
        self.fc2_sub_a = nn.Linear(64, 64)
        self.actions = nn.Linear(64, num_actions)
        self.sw_actions = nn.Linear(64, 2)
        self.value = nn.Linear(64, 1)
        self.value.weight.data.mul_(0.1)
        self.value.bias.data.zero_()


class Controller(nn.Module):
    """Gate 59->64->64->2, router 59->64->64->7, critic 129->64->64->1 (Tanh)."""

    def __init__(self, actor_dim: int, critic_dim: int, gate_bias: float = 1.5, actions: int = 7) -> None:
        super().__init__()
        self.actor_dim, self.critic_dim, self.action_count = actor_dim, critic_dim, actions
        self.net = _GateRouterValueNet(actor_dim, actions)
        self.net.fc1_v = nn.Linear(critic_dim, 64)
        nn.init.zeros_(self.net.sw_actions.weight)
        self.net.sw_actions.bias.data.copy_(torch.tensor([gate_bias, -gate_bias]))

    def forward(self, actor: Tensor, critic: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        n = self.net
        value = n.value(torch.tanh(n.fc2_v(torch.tanh(n.fc1_v(critic))))).squeeze(1)
        gate = n.sw_actions(torch.tanh(n.fc2_sw_a(torch.tanh(n.fc1_sw_a(actor)))))
        route = n.actions(torch.tanh(n.fc2_sub_a(torch.tanh(n.fc1_sub_a(actor)))))
        return value, gate, route

    def dists(self, actor: Tensor, critic: Tensor, active: Tensor, legal: Tensor
              ) -> Tuple[Tensor, Categorical, Categorical]:
        """Router masks the active and unaffordable primitives; Stay is always legal."""
        value, gl, rl = self(actor, critic)
        route_ok = legal.clone()
        route_ok.scatter_(1, active[:, None], False)
        can_switch = route_ok.any(1)
        route_ok[~can_switch, (active[~can_switch] + 1) % self.action_count] = True
        gate_ok = torch.stack((torch.ones_like(can_switch), can_switch), 1)
        return (value, Categorical(logits=gl.masked_fill(~gate_ok, -1e9)),
                Categorical(logits=rl.masked_fill(~route_ok, -1e9)))


def load_controller(path: str) -> Tuple[Controller, Dict[str, Any]]:
    """Frozen controller in evaluation mode and its training configuration."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    policy = Controller(ck['actor_dim'], ck['critic_dim'], actions=ck.get('actions', 7))
    policy.load_state_dict(ck['state_dict'])
    policy.requires_grad_(False)
    policy.eval()
    return policy, dict(ck['config'])


def critic_input(env: SwitchEnv, obs: Tensor) -> Tensor:
    return torch.cat((obs, env.privileged()), 1)


# ----------------------------------------------------------------------------- PPO
@torch.no_grad()
def collect(policy: Controller, env: SwitchEnv, scale: float, deterministic: bool = False,
            lam: float = .95) -> Dict[str, Tensor]:
    """Complete episodes; return decision-epoch samples with GAE advantages (gamma = 1)."""
    steps = []
    while not env.done.all():
        due = env.decision_due()
        gate = torch.zeros(env.size, dtype=torch.long)
        target = env.active.clone()
        rec = None
        if due.any():
            obs = env.observe()
            critic = critic_input(env, obs)
            active, legal = env.active.clone(), env.legal_targets()
            value, gd, rd = policy.dists(obs, critic, active, legal)
            if deterministic:
                g, t = gd.logits.argmax(1), rd.logits.argmax(1)
            else:
                g, t = gd.sample(), rd.sample()
            gate, target = torch.where(due, g, 0), torch.where(due, t, env.active)
            logp = gd.log_prob(g) + g * rd.log_prob(t)
            rec = dict(actor=obs, critic=critic, active=active, legal=legal, gate=g, target=t, logp=logp, value=value)
        reward = env.step(gate, target, due) / scale
        steps.append((due.clone(), reward, rec))
    if deterministic:
        return {}
    T, G = len(steps), env.size
    adv, ret = torch.zeros(T, G), torch.zeros(T, G)
    acc, nxt, gae = torch.zeros(G), torch.zeros(G), torch.zeros(G)
    for t in reversed(range(T)):
        due, reward, rec = steps[t]
        acc = acc + reward.float()
        if rec is None:
            continue
        v = rec['value']
        delta = acc + nxt - v
        new = delta + lam * gae
        adv[t] = torch.where(due, new, 0.)
        ret[t] = torch.where(due, new + v, 0.)
        gae = torch.where(due, new, gae)
        nxt = torch.where(due, v, nxt)
        acc = torch.where(due, torch.zeros_like(acc), acc)
    keys = ('actor', 'critic', 'active', 'legal', 'gate', 'target', 'logp', 'value')
    batch: Dict[str, List[Tensor]] = {k: [] for k in keys + ('adv', 'ret')}
    for t, (due, _, rec) in enumerate(steps):
        if rec is None:
            continue
        for k in keys:
            batch[k].append(rec[k][due])
        batch['adv'].append(adv[t][due])
        batch['ret'].append(ret[t][due])
    return {k: torch.cat(v) for k, v in batch.items()}


def ppo_update(policy: Controller, opt: torch.optim.Optimizer, batch: Dict[str, Tensor], epochs: int = 4,
               minibatch: int = 512, entropy: float = .01, clip: float = .2, vf: float = .5,
               actor_weight: float = 1.) -> Dict[str, float]:
    """Clipped PPO; the router term counts only where the gate chose Switch."""
    adv = batch['adv']
    adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)
    logs = []
    for _ in range(epochs):
        for ids in torch.randperm(len(adv)).split(minibatch):
            b = {k: v[ids] for k, v in batch.items()}
            value, gd, rd = policy.dists(b['actor'], b['critic'], b['active'], b['legal'])
            logp = gd.log_prob(b['gate']) + b['gate'] * rd.log_prob(b['target'])
            ratio = (logp - b['logp']).exp()
            surr = torch.minimum(ratio * adv[ids], ratio.clamp(1 - clip, 1 + clip) * adv[ids])
            ent = (gd.entropy() + b['gate'] * rd.entropy()).mean()
            vl = (value - b['ret']).square().mean()
            loss = actor_weight * (-surr.mean() - entropy * ent) + vf * vl
            if not torch.isfinite(loss):
                raise FloatingPointError('non-finite PPO loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = nn.utils.clip_grad_norm_(policy.parameters(), .5)
            opt.step()
            logs.append([float(-surr.mean()), float(vl), float(ent), float(gn)])
    m = np.mean(logs, 0)
    return dict(policy_loss=m[0], value_loss=m[1], entropy=m[2], grad_norm=m[3])


def behaviour_clone(policy: Controller, labels: Dict[str, Tensor], epochs: int = 20,
                    batch_size: int = 1024, lr: float = 1e-3) -> Dict[str, float]:
    """Initialise gate and router by imitating the rolling oracle's decisions."""
    obs = labels['obs'].float().clone()
    active, legal, action = labels['active'], labels['legal'], labels['action']
    switch = (action != active).long()
    first = torch.zeros(len(obs), dtype=torch.bool)
    critic = torch.zeros(len(obs), policy.critic_dim)
    params = [q for name, q in policy.named_parameters() if name.split('.')[1] in ACTOR_MODULES]
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(epochs):
        for ids in torch.randperm(len(obs)).split(batch_size):
            _, gd, rd = policy.dists(obs[ids], critic[ids], active[ids], legal[ids])
            sw, f = switch[ids], first[ids]
            lp = (torch.where(f, 0., gd.log_prob(sw))
                  + torch.where(sw.bool() | f, rd.log_prob(action[ids]), torch.zeros(len(ids))))
            w = torch.where(sw.bool() & ~f, 1., 1.)
            loss = -(w * lp).sum() / w.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.)
            opt.step()
    with torch.no_grad():
        _, gd, rd = policy.dists(obs, critic, active, legal)
        g, t = gd.logits.argmax(1), rd.logits.argmax(1)
        pred = torch.where(g.bool(), t, active)
    sw = switch.bool()
    return dict(bc_samples=len(obs), bc_switch_rate=float(switch.float().mean()),
                bc_gate_acc_switch=float((g[sw] == 1).float().mean()),
                bc_gate_acc_stay=float((g[~sw] == 0).float().mean()),
                bc_action_acc_switch=float((pred[sw] == action[sw]).float().mean()))


# ----------------------------------------------------------------------------- deployment
@torch.no_grad()
def run_controller(policy: Controller, a: Tensor, b: Tensor, start: Tensor, z: Tensor, budget: int,
                   multipliers: Dict[str, float], interval: int = 10, env_class: type = SwitchEnv,
                   **env_kwargs: Any) -> Dict[str, Any]:
    """Deterministic (argmax) deployment; the first decision is taken at call 0."""
    env = env_class(a, b, start, z, budget, multipliers, switch_cost=0., interval=interval, **env_kwargs)
    critic = torch.zeros(env.size, policy.critic_dim)
    while not env.done.all():
        due = env.decision_due()
        gate = torch.zeros(env.size, dtype=torch.long)
        target = env.active.clone()
        if due.any():
            _, gd, rd = policy.dists(env.observe(), critic, env.active.clone(), env.legal_targets())
            g, t = gd.logits.argmax(1), rd.logits.argmax(1)
            gate = torch.where(due, g, 0)
            target = torch.where(due, t, env.active)
        env.step(gate, target, due)
    return env.result()


# ----------------------------------------------------------------------------- oracle
@torch.no_grad()
def continuation(env: SwitchEnv, j: int) -> Tensor:
    """Remaining budget-normalised AUC (plus switch cost) if primitive j runs to the end."""
    e = clone_env(env)
    e.reference = None
    total = torch.zeros(e.size, dtype=e.theta.dtype)
    first = True
    while not e.done.all():
        if first:
            decided = ~e.done
            gate = (e.active != j).long()
            target = torch.full_like(e.active, j)
            first = False
        else:
            decided = torch.zeros_like(e.done)
            gate, target = torch.zeros_like(e.active), e.active
        total -= e.step(gate, target, decided)
    return total


def clone_env(env: SwitchEnv) -> SwitchEnv:
    """Independent copy of all mutable solve state; payoffs and starts are shared."""
    result = object.__new__(type(env))
    for name, value in vars(env).items():
        if isinstance(value, Tensor) and name not in ('a', 'b', 'start', 'z', 'reference'):
            value = value.clone()
        elif isinstance(value, list):
            value = list(value)
        setattr(result, name, value)
    return result


@torch.no_grad()
def rolling_oracle(env: SwitchEnv, actions: Tuple[int, ...] = tuple(range(len(LIBRARY))),
                   tol: float = 1e-6) -> Tuple[Dict[str, Any], Dict[str, Tensor]]:
    """At each decision run every allowed primitive to the end from a copy of the full state,
    execute the best (Stay on ties within `tol`) until the next decision, and record labels."""
    labels: Dict[str, List[Tensor]] = {k: [] for k in ('obs', 'active', 'legal', 'action', 'rows')}
    while not env.done.all():
        due = env.decision_due()
        if due.any():
            costs = env.theta.new_full((env.size, len(LIBRARY)), float('inf'))
            for j in actions:
                costs[:, j] = continuation(env, j)
            legal = env.legal_targets()
            costs = costs.masked_fill(~legal, float('inf'))
            stay = costs.gather(1, env.active[:, None]).squeeze(1)
            best, action = costs.min(1)
            action = torch.where(stay - best <= tol, env.active, action)
            rows = due & ~env.done
            labels['obs'].append(env.observe()[rows])
            labels['active'].append(env.active[rows])
            labels['legal'].append(legal[rows])
            labels['action'].append(action[rows])
            labels['rows'].append(rows.nonzero().flatten())
            env.step((action != env.active).long(), action, due)
        else:
            env.step(torch.zeros_like(env.active), env.active, due)
    return env.result(), {k: torch.cat(v) for k, v in labels.items()}
