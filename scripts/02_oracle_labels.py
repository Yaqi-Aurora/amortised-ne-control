"""Step 2: pools, step sizes, fixed-solver references and rolling-oracle labels (3x3-5x5).

  python scripts/02_oracle_labels.py --seeds 0,1,2
Needs step 1. Writes runs/cache/ (about 1-2 minutes per size and seed for the oracle).
"""
from _common import parser, seeds
from amortised_ne.pipeline import SIZES, Workspace, oracle_labels

args = parser(__doc__).parse_args()
ws = Workspace(args.workdir)
ws.step_multipliers()
for s in seeds(args):
    for split in ('train', 'dev'):
        for n in SIZES:
            ws.reference(split, n, s)
    for n in SIZES:
        oracle_labels(ws, n, s)
