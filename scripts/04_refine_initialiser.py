"""Step 4: controller-aware refinement (replay of 9 starts, value model, value-guided fine-tuning).

  python scripts/04_refine_initialiser.py --seeds 0,1,2
Needs step 3. Writes runs/models/value/ and runs/models/initialiser/refined_seed{s}.pt (a few minutes per seed).
"""
from _common import parser, seeds
from amortised_ne.controller import load_controller
from amortised_ne.pipeline import Workspace
from amortised_ne import value as V

args = parser(__doc__).parse_args()
ws = Workspace(args.workdir)
for s in seeds(args):
    policy, cfg = load_controller(str(ws.root / 'models' / 'controller' / f'full_seed{s}.pt'))
    fitted = V.train_value(ws, policy, cfg, s)
    print(V.refine(ws, policy, cfg, V.load_value(fitted['checkpoint']), s), flush=True)
