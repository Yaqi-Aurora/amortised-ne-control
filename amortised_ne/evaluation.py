"""Main-table evaluation (paper Tables 2 and 3): starts x downstream solver policies.

Methods on the evaluation panel (1,024 roots per size), for every seed, size and budget:
  original__opt   Original Atlas + fixed Optimistic  (M1, the normaliser)
  original__full  Original Atlas + Full
  refined__opt    Refined Atlas + fixed Optimistic
  refined__full   Refined Atlas + Full               (ours)
R_C(A) = sum over roots of the seed-mean AUC of A / the same sum for M1 (lower is better).
Paired contrasts D(A - B) = (sum A - sum B) / sum M1 use a 10,000-replicate root bootstrap.
"""
from __future__ import annotations

import json
from typing import Any, Dict, Iterable

import numpy as np
import torch

from amortised_ne.controller import load_controller
from amortised_ne.initialiser import load_initialiser, starts_and_context
from amortised_ne.pipeline import SEEDS, SIZES, Workspace, save_json, solve

METHODS = ('original__opt', 'original__full', 'refined__opt', 'refined__full')
BUDGETS = (200, 400, 1000)
CONTRASTS = (('refined__opt', 'original__opt'), ('refined__full', 'original__full'),
             ('original__full', 'original__opt'), ('refined__full', 'refined__opt'),
             ('refined__full', 'original__opt'))
BOOT_REPS, BOOT_SEED = 10000, 20261119


def run(ws: Workspace, seeds: Iterable[int] = SEEDS, sizes: Iterable[int] = SIZES,
        budgets: Iterable[int] = BUDGETS) -> None:
    """Per-root AUC and initial gap of every method; one file per (budget, method, size, seed)."""
    torch.set_num_threads(1)
    for s in seeds:
        policy, cfg = load_controller(str(ws.root / 'models' / 'controller' / f'full_seed{s}.pt'))
        original = load_initialiser(str(ws.initialiser_checkpoint('original', s)), s)
        refined = load_initialiser(str(ws.initialiser_checkpoint('refined', s)), s)
        mult = ws.step_multipliers()
        for n in sizes:
            a, b, roots = ws.games('evaluation', n)
            start_o, z = starts_and_context(original, a, b)
            start_r, _ = starts_and_context(refined, a, b, z)
            for c in budgets:
                for method in METHODS:
                    path = ws.path('results', 'main', f'C{c}', f'{method}_n{n}_s{s}.npz')
                    if path.exists():
                        continue
                    start = start_o if method.startswith('original') else start_r
                    res = solve(method.split('__')[1].replace('opt', 'optimistic'), a, b, start, z, c, mult[n], policy)
                    np.savez_compressed(path, roots=roots, auc=res['auc'].astype(np.float64),
                                        initial_gap=res['curve'][:, 0].astype(np.float64),
                                        switches=res['switches'].astype(np.int64))
                print(f'evaluated seed {s} size {n}', flush=True)


def _load(ws: Workspace, c: int, method: str, n: int, seeds: Iterable[int]) -> Dict[str, np.ndarray]:
    rows = [np.load(ws.root / 'results' / 'main' / f'C{c}' / f'{method}_n{n}_s{s}.npz') for s in seeds]
    assert all(np.array_equal(r['roots'], rows[0]['roots']) for r in rows)
    return {k: np.stack([r[k] for r in rows]) for k in ('auc', 'initial_gap', 'switches')}


def _bootstrap(a: np.ndarray, b: np.ndarray, ref: np.ndarray, rng: np.random.Generator) -> list:
    stats = []
    for _ in range(BOOT_REPS // 500):
        i = rng.integers(0, len(ref), (500, len(ref)))
        stats.append((a[i].sum(1) - b[i].sum(1)) / ref[i].sum(1))
    return np.percentile(np.concatenate(stats), [2.5, 97.5]).tolist()


def summarise(ws: Workspace, seeds: Iterable[int] = SEEDS, sizes: Iterable[int] = SIZES,
              budgets: Iterable[int] = BUDGETS) -> Dict[str, Any]:
    """Tables 2 and 3 plus the 2x2 paired contrasts (JSON and a plain-text table)."""
    seeds = list(seeds)
    rng = np.random.default_rng(BOOT_SEED)
    out: Dict[str, Any] = dict(rows=[], contrasts=[])
    for c in budgets:
        for n in sizes:
            data = {m: _load(ws, c, m, n, seeds) for m in METHODS}
            m1 = data['original__opt']['auc'].mean(0)
            for m in METHODS:
                auc = data[m]['auc'].mean(0)
                out['rows'].append(dict(budget=c, size=n, method=m, R=float(auc.sum() / m1.sum()),
                                        initial_gap=float(data[m]['initial_gap'].mean()),
                                        switches=float(data[m]['switches'].mean())))
            for a, b in CONTRASTS:
                x, y = data[a]['auc'].mean(0), data[b]['auc'].mean(0)
                out['contrasts'].append(dict(budget=c, size=n, A=a, B=b, D=float((x.sum() - y.sum()) / m1.sum()),
                                             ci95=_bootstrap(x, y, m1, rng),
                                             relative_reduction=float(1 - x.sum() / y.sum())))
    save_json(ws.path('results', 'main', 'SUMMARY.json'), out)
    lines = ['budget size ' + ' '.join(f'{m:>15}' for m in METHODS)]
    for c in budgets:
        for n in sizes:
            vals = {r['method']: r['R'] for r in out['rows'] if r['budget'] == c and r['size'] == n}
            lines.append(f'{c:6d} {n:4d} ' + ' '.join(f'{vals[m]:15.3f}' for m in METHODS))
    (ws.root / 'results' / 'main' / 'TABLE.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    return out


def compare_with_paper(summary: Dict[str, Any], reference_path: str) -> None:
    """Print the absolute differences to the paper's numbers (reference_results/main_table.json)."""
    paper = json.loads(open(reference_path).read())['values']
    for row in summary['rows']:
        key = f"{row['method']}_C{row['budget']}_n{row['size']}"
        if key in paper:
            print(f'{key:32s} R ours {row["R"]:.3f}  paper {paper[key]:.3f}  |diff| {abs(row["R"] - paper[key]):.3f}')
