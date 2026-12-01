"""Step 6: Full-L, one controller for 3, 4, 5, 10, 20, 50 and 100 actions (paper Sec. 5.6).

  python scripts/06_train_full_l.py --seeds 0
Needs step 1. Builds the multi-size pools, re-tunes steps, computes references and oracle labels,
then trains (about 8 core-hours per seed in total; two threads).
"""
from _common import parser, seeds
from amortised_ne import multisize as M
from amortised_ne.pipeline import Workspace

p = parser(__doc__)
p.add_argument('--updates', type=int, default=1500, help='PPO updates (1500 in the paper)')
args = p.parse_args()
ws = Workspace(args.workdir)
for s in seeds(args):
    print(M.train(ws, s, updates=args.updates), flush=True)
