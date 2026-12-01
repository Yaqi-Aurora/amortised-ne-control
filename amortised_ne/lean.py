"""Compiled float64 single-game solves for the multi-size controller (Full-L, paper Sec. 5.6).

Same primitives, memories, call accounting and gate/router rules as ``solvers.SwitchEnv``,
written as scalar loops so that every reduction has a fixed order. Used for the fixed-solver
references of Full-L training and for its evaluation at 3-100 actions.

State layout per game: rows of ``state`` = (theta, previous operator output, anchor, previous
displacement). Scalars: calls, updates, dwell, switches, active, last decision, movement,
alignment, trend, oscillation, then five lagged-gap slots (unused by Full-L).
"""
from __future__ import annotations

import numpy as np
from numba import njit

OPT, EG, FP, GDA, MIRROR, PROX, ANCHOR = range(7)
COSTS = np.array([1, 2, 1, 1, 1, 1, 1], dtype=np.int64)


@njit(cache=True)
def operator(A, BT, th, n, g):
    m = th.shape[0] - n
    for i in range(n):
        s = 0.0
        for j in range(m):
            s += A[i, j] * th[n + j]
        g[i] = s
    for j in range(m):
        s = 0.0
        for i in range(n):
            s += BT[j, i] * th[i]
        g[n + j] = s


@njit(cache=True)
def _proj_part(v, lo, hi, out, buf, cum):
    k = hi - lo
    for i in range(k):
        buf[i] = v[lo + i]
    for i in range(1, k):
        key = buf[i]
        j = i - 1
        while j >= 0 and buf[j] < key:
            buf[j + 1] = buf[j]
            j -= 1
        buf[j + 1] = key
    c = 0.0
    rho = 0
    for i in range(k):
        c += buf[i]
        cum[i] = c - 1.0
        if buf[i] > cum[i] / (i + 1.0):
            rho += 1
    if rho < 1:
        rho = 1
    thr = cum[rho - 1] / rho
    for i in range(k):
        d = v[lo + i] - thr
        out[lo + i] = d if d > 0.0 else 0.0


@njit(cache=True)
def project(v, n, out, buf, cum):
    _proj_part(v, 0, n, out, buf, cum)
    _proj_part(v, n, v.shape[0], out, buf, cum)


@njit(cache=True)
def gap_from(g, th, n):
    length = th.shape[0]
    mx, cur = -1e300, 0.0
    for i in range(n):
        cur += th[i] * g[i]
        if g[i] > mx:
            mx = g[i]
    r1 = mx - cur
    mx, cur = -1e300, 0.0
    for j in range(n, length):
        cur += th[j] * g[j]
        if g[j] > mx:
            mx = g[j]
    r2 = mx - cur
    return (r1 if r1 > 0.0 else 0.0) + (r2 if r2 > 0.0 else 0.0)


@njit(cache=True)
def candidate(j, A, BT, th, g, p, h, k, alpha, n, out, tmp, g2, buf, cum):
    """Update of primitive j from th (p: previous operator output, h: anchor, k: updates)."""
    length = th.shape[0]
    if j == OPT:
        for i in range(length):
            tmp[i] = th[i] + alpha[OPT] * (2.0 * g[i] - p[i])
        project(tmp, n, out, buf, cum)
        return 0
    if j == EG:
        for i in range(length):
            tmp[i] = th[i] + alpha[EG] * g[i]
        project(tmp, n, out, buf, cum)
        operator(A, BT, out, n, g2)
        for i in range(length):
            tmp[i] = th[i] + alpha[EG] * g2[i]
        project(tmp, n, out, buf, cum)
        return 1
    if j == FP:
        eta = 1.0 / (k + 1.0)
        bx, by = 0, n
        for i in range(1, n):
            if g[i] > g[bx]:
                bx = i
        for i in range(n + 1, length):
            if g[i] > g[by]:
                by = i
        for i in range(length):
            br = 1.0 if (i == bx or i == by) else 0.0
            tmp[i] = th[i] + eta * (br - th[i])
        project(tmp, n, out, buf, cum)
        return 0
    if j == GDA:
        for i in range(length):
            tmp[i] = th[i] + alpha[GDA] * g[i]
        project(tmp, n, out, buf, cum)
        return 0
    if j == MIRROR:
        for lo, hi in ((0, n), (n, length)):
            mx = -1e300
            for i in range(lo, hi):
                if alpha[MIRROR] * g[i] > mx:
                    mx = alpha[MIRROR] * g[i]
            s = 0.0
            for i in range(lo, hi):
                tmp[i] = th[i] * np.exp(alpha[MIRROR] * g[i] - mx)
                s += tmp[i]
            if s < 1e-12:
                s = 1e-12
            for i in range(lo, hi):
                out[i] = tmp[i] / s
        return 0
    if j == PROX:
        for i in range(length):
            tmp[i] = th[i] + alpha[PROX] * g[i]
        project(tmp, n, out, buf, cum)
        for i in range(length):
            tmp[i] = 0.5 * th[i] + 0.5 * out[i]
        project(tmp, n, out, buf, cum)
        return 0
    for i in range(length):
        tmp[i] = th[i] + alpha[ANCHOR] * g[i] + 0.25 * (h[i] - th[i])
    project(tmp, n, out, buf, cum)
    return 0


@njit(cache=True)
def _pool(v, n, out, off):
    length = v.shape[0]
    stats = np.empty(8)
    for side in range(2):
        lo, hi = (0, n) if side == 0 else (n, length)
        k = hi - lo
        s, sq, mn, mx = 0.0, 0.0, 1e300, -1e300
        for i in range(lo, hi):
            s += v[i]
            sq += v[i] * v[i]
            if v[i] < mn:
                mn = v[i]
            if v[i] > mx:
                mx = v[i]
        stats[4 * side + 0] = s / k
        stats[4 * side + 1] = mn
        stats[4 * side + 2] = mx
        stats[4 * side + 3] = np.sqrt(sq / k)
    for q in range(4):
        out[off + q] = (stats[q] + stats[4 + q]) / 2.0
        out[off + 4 + q] = abs(stats[q] - stats[4 + q])


@njit(cache=True)
def _mlp(obs, W1, b1, W2, b2, W3, b3, h1, h2, out):
    for i in range(W1.shape[0]):
        s = b1[i]
        for j in range(W1.shape[1]):
            s += W1[i, j] * obs[j]
        h1[i] = np.tanh(s)
    for i in range(W2.shape[0]):
        s = b2[i]
        for j in range(W2.shape[1]):
            s += W2[i, j] * h1[j]
        h2[i] = np.tanh(s)
    for i in range(W3.shape[0]):
        s = b3[i]
        for j in range(W3.shape[1]):
            s += W3[i, j] * h2[j]
        out[i] = s


@njit(cache=True)
def initialize(start, initial):
    length = len(start)
    state = np.zeros((4, length))
    state[0] = start
    state[2] = 2.0 / length
    scalar = np.zeros(15)
    scalar[4], scalar[5] = initial, -1e9
    return state, scalar


@njit(cache=True)
def observe(state, scalar, z, budget, normalized, actions):
    """Actor observation; with ``normalized`` the strategy-like vectors are scaled by n."""
    n = state.shape[1] // 2
    width = len(z)
    obs = np.empty(width + 32 + actions + 8)
    obs[:width] = z
    for part in range(4):
        vector = state[part].copy()
        if normalized and part != 1:
            vector *= n
        _pool(vector, n, obs, width + 8 * part)
    off = width + 32
    for q in range(actions):
        obs[off + q] = 1.0 if q == int(scalar[4]) else 0.0
    off += actions
    obs[off] = scalar[0] / budget
    obs[off + 1] = scalar[1] / budget
    obs[off + 2] = scalar[2] / budget
    obs[off + 3] = np.log(1 + scalar[3])
    obs[off + 4:off + 8] = scalar[6:10]
    return obs


@njit(cache=True)
def choose(obs, active, allowed, remaining, weights):
    """Argmax gate; argmax router over affordable, allowed, non-active primitives."""
    h1 = np.empty(weights[0].shape[0])
    h2 = np.empty(weights[2].shape[0])
    gate = np.empty(2)
    route = np.empty(len(allowed))
    _mlp(obs, weights[0], weights[1], weights[2], weights[3], weights[4], weights[5], h1, h2, gate)
    _mlp(obs, weights[6], weights[7], weights[8], weights[9], weights[10], weights[11], h1, h2, route)
    target, best = -1, -1e300
    for j in range(len(allowed)):
        if allowed[j] and j != active and COSTS[j] <= remaining:
            if route[j] > best:
                target, best = j, route[j]
    switch = target >= 0 and gate[1] > gate[0]
    return (target if switch else active), switch


@njit(cache=True)
def advance(a, bt, state, scalar, chosen, switch, alpha):
    """One realised update of `chosen`, maintaining every primitive memory."""
    n = a.shape[0]
    length = 2 * n
    th, previous, anchor, delta = state[0], state[1], state[2], state[3]
    g, g2, nxt, tmp, anc, buf, cum = [np.empty(length) for _ in range(7)]
    operator(a, bt, th, n, g)
    candidate(ANCHOR, a, bt, th, g, previous, anchor, int(scalar[1]), alpha, n, anc, tmp, g2, buf, cum)
    if chosen == ANCHOR:
        nxt[:] = anc
        cost = 1
    else:
        candidate(chosen, a, bt, th, g, previous, anchor, int(scalar[1]), alpha, n, nxt, tmp, g2, buf, cum)
        cost = COSTS[chosen]
    movement, dot, previous_norm = 0., 0., 0.
    for i in range(length):
        d = nxt[i] - th[i]
        movement += d * d
        dot += d * delta[i]
        previous_norm += delta[i] * delta[i]
        anchor[i] = (scalar[1] * anchor[i] + anc[i]) / (scalar[1] + 1)
    movement = np.sqrt(movement)
    alignment = dot / max(movement * np.sqrt(previous_norm), 1e-12)
    scalar[8] = min(5., max(-5., np.log((movement + 1e-9) / (scalar[6] + 1e-9))))
    scalar[9] = .8 * scalar[9] + .2 * (1. if alignment < 0 else 0.)
    scalar[6], scalar[7] = movement, alignment
    for i in range(length):
        state[1, i] = g[i]
        state[3, i] = nxt[i] - state[0, i]
        state[0, i] = nxt[i]
    scalar[0] += cost
    scalar[1] += 1
    scalar[2] = 1 if switch else scalar[2] + 1
    scalar[3] += 1 if switch else 0
    scalar[4] = chosen
    return cost


@njit(cache=True)
def controller_curve(a, bt, start, z, alpha, budget, allowed, initial, normalized, weights):
    """Deterministic controller solve: gap curve on the call grid, executed sequence, switches."""
    state, scalar = initialize(start, initial)
    g = np.empty(len(start))
    operator(a, bt, state[0], a.shape[0], g)
    current_gap = gap_from(g, state[0], a.shape[0])
    curve = np.full(budget + 1, current_gap)
    sequence = np.full(budget + 1, -1, dtype=np.int64)
    while scalar[0] < budget:
        call = int(scalar[0])
        active = int(scalar[4])
        chosen, switch = active, False
        if call - scalar[5] >= 10:
            obs = observe(state, scalar, z, budget, normalized, len(allowed))
            chosen, switch = choose(obs, active, allowed, budget - call, weights)
            scalar[5] = call
        cost = COSTS[chosen]
        if call + cost > budget:
            break
        sequence[int(scalar[1])] = chosen
        advance(a, bt, state, scalar, chosen, switch, alpha)
        operator(a, bt, state[0], a.shape[0], g)
        new_gap = gap_from(g, state[0], a.shape[0])
        for k in range(1, cost + 1):
            curve[call + k] = current_gap + (new_gap - current_gap) * k / cost
        current_gap = new_gap
        curve[int(scalar[0]) + 1:] = current_gap
    return curve, sequence[:int(scalar[1])], int(scalar[3])


@njit(cache=True)
def fixed_curve(a, bt, start, alpha, budget, primitive):
    """Gap curve of one fixed primitive with the same memory semantics."""
    state, scalar = initialize(start, primitive)
    g = np.empty(len(start))
    operator(a, bt, state[0], a.shape[0], g)
    gap = gap_from(g, state[0], a.shape[0])
    curve = np.full(budget + 1, gap)
    while scalar[0] < budget:
        call = int(scalar[0])
        cost = COSTS[primitive]
        if call + cost > budget:
            break
        advance(a, bt, state, scalar, primitive, False, alpha)
        operator(a, bt, state[0], a.shape[0], g)
        new_gap = gap_from(g, state[0], a.shape[0])
        for k in range(1, cost + 1):
            curve[call + k] = gap + (new_gap - gap) * k / cost
        gap = new_gap
        curve[int(scalar[0]) + 1:] = gap
    return curve


def actor_weights(policy: object) -> tuple:
    """Gate and router weights of a torch Controller as float64 arrays."""
    net = policy.net
    values = []
    for layer in (net.fc1_sw_a, net.fc2_sw_a, net.sw_actions, net.fc1_sub_a, net.fc2_sub_a, net.actions):
        values.extend([np.ascontiguousarray(layer.weight.detach().cpu().double().numpy()),
                       np.ascontiguousarray(layer.bias.detach().cpu().double().numpy())])
    return tuple(values)
