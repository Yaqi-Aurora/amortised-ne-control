"""Step 7: Full-L from uniform starts at C = 200 on 3-100 actions (15, 30, 75 held out).

  python scripts/07_evaluate_full_l.py
Reports, per size, seed-mean AUC of Full-L, of every fixed primitive and of M1, and the
reduction relative to the best fixed primitive. Writes runs/results/full_l/SUMMARY.json.
"""
import json

import numpy as np
import torch

from _common import ROOT, parser, seeds
from amortised_ne import multisize as M
from amortised_ne.controller import load_controller
from amortised_ne.pipeline import Workspace, save_json

args = parser(__doc__).parse_args()
ws = Workspace(args.workdir)
torch.set_num_threads(1)
per_seed = {n: [] for n in M.EVAL_SIZES}
for s in seeds(args):
    policy, _ = load_controller(str(ws.root / 'models' / 'controller' / f'full_l_seed{s}.pt'))
    for n in M.EVAL_SIZES:
        path = ws.path('results', 'full_l', f'n{n}_s{s}.npz')
        if not path.exists():
            np.savez_compressed(path, **M.evaluate(ws, policy, s, n))
        per_seed[n].append(dict(np.load(path)))
paper = json.loads((ROOT / 'reference_results' / 'full_l.json').read_text())['values']
summary = {}
for n, rows in per_seed.items():
    mean = {k: float(np.mean([r[k] for r in rows], 0).mean()) for k in rows[0] if k != 'roots'}
    best = min(mean[f'fixed{j}'] for j in range(7))
    summary[str(n)] = dict(mean, held_out=n in M.HELD_OUT, reduction_vs_best_fixed=1 - mean['full_l'] / best,
                           full_l_minus_fixed_over_m1={f'fixed{j}': (mean['full_l'] - mean[f'fixed{j}']) / mean['m1'] for j in range(7)})
    print(f'n={n:3d}{"*" if n in M.HELD_OUT else " "} Full-L AUC {mean["full_l"]:.5f}  best fixed {best:.5f}  '
          f'reduction {summary[str(n)]["reduction_vs_best_fixed"]:.3f} (paper {paper[str(n)]["full_l_vs_best_fixed"]:.3f})')
save_json(ws.path('results', 'full_l', 'SUMMARY.json'), summary)
