"""Step 0: import the frozen payoff recogniser that provides the game representation.

The recogniser is not distributed with this repository. It is the payoff recogniser of
"On the Geometry of Games and Their Solvers" (https://arxiv.org/abs/2605.29919). Train it with
the code released for that paper; its `scripts/train_recognisers.py` writes one folder per seed,
`outputs/models/full/seed_{s}/model.pt`. Then run, from this repository:

  python scripts/00_import_recogniser.py --source <path>/outputs/models/full --seeds 0,1,2

Each seed's weights are checked against this repository's architecture and written to
weights/recogniser/seed{s}.pt. Seed s of every later step uses recogniser seed s.
"""
import argparse
from pathlib import Path

import torch

from _common import ROOT
from amortised_ne.nets import WEIGHTS, Recognizer

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--source', required=True, help='folder containing seed_0, seed_1, seed_2 (each with model.pt)')
p.add_argument('--seeds', default='0,1,2')
args = p.parse_args()
WEIGHTS.mkdir(parents=True, exist_ok=True)
for s in [int(x) for x in args.seeds.split(',')]:
    state = torch.load(Path(args.source) / f'seed_{s}' / 'model.pt', map_location='cpu', weights_only=True)
    model = Recognizer(12)
    model.load_state_dict(state)          # strict: fails if the architecture differs
    torch.save({'model': model.state_dict()}, WEIGHTS / f'seed{s}.pt')
    print(f'seed {s}: imported to {(WEIGHTS / f"seed{s}.pt").relative_to(ROOT)}')
