"""Step 3: Full controller (behavioural cloning + 1,500 PPO updates on 3x3, 4x4, 5x5).

  python scripts/03_train_controller.py --seeds 0
Needs step 2. Writes runs/models/controller/full_seed{s}.pt (about 15-20 minutes per seed, one thread).
"""
from _common import parser, seeds
from amortised_ne.pipeline import Workspace, train_controller

p = parser(__doc__)
p.add_argument('--updates', type=int, default=1500, help='PPO updates (1500 in the paper)')
args = p.parse_args()
ws = Workspace(args.workdir)
for s in seeds(args):
    print(train_controller(ws, s, updates=args.updates), flush=True)
