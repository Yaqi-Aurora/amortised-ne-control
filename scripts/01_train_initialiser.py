"""Step 1: Original Atlas initialiser (Stage A router, then Stage B action head).

  python scripts/01_train_initialiser.py --seeds 0,1,2
Writes runs/models/initialiser/{stageA,original}_seed{s}.pt (about 2 minutes per seed).
"""
import numpy as np
import torch

from _common import ROOT, parser, seeds
from amortised_ne.initialiser import train_head, train_router
from amortised_ne.pipeline import Workspace, save_json

args = parser(__doc__).parse_args()
ws = Workspace(args.workdir)
torch.set_num_threads(1)
d = np.load(ROOT / 'data' / 'initialiser_games.npz')
a, b = torch.tensor(d['a']), torch.tensor(d['b'])
for s in seeds(args):
    stage_a = train_router(s, a, b, d['train'], d['dev'])
    torch.save(dict(state_dict=stage_a['state_dict'], epoch=stage_a['epoch']), ws.initialiser_checkpoint('stageA', s))
    stage_b = train_head(s, stage_a['state_dict'], a, b, d['train'], d['dev'])
    torch.save(dict(state_dict=stage_b['state_dict'], epoch=stage_b['epoch']), ws.initialiser_checkpoint('original', s))
    save_json(ws.path('results', 'initialiser', f'seed{s}.json'),
              dict(stageA=dict(epoch=stage_a['epoch'], dev_L200=stage_a['dev_L200'], history=stage_a['history']),
                   stageB=dict(epoch=stage_b['epoch'], dev_L200=stage_b['dev_L200'], history=stage_b['history'])))
    print(f'seed {s}: Stage A epoch {stage_a["epoch"]}, Stage B epoch {stage_b["epoch"]}', flush=True)
