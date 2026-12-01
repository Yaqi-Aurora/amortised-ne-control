"""Step 5: Tables 2 and 3 on the evaluation panel (1,024 roots per size, C = 200, 400, 1000).

  python scripts/05_evaluate_main.py
Needs steps 1-4 for all seeds listed. Writes runs/results/main/{SUMMARY.json,TABLE.txt}.
"""
from _common import ROOT, parser, seeds
from amortised_ne.evaluation import compare_with_paper, run, summarise
from amortised_ne.pipeline import Workspace

args = parser(__doc__).parse_args()
ws = Workspace(args.workdir)
run(ws, seeds(args))
compare_with_paper(summarise(ws, seeds(args)), str(ROOT / 'reference_results' / 'main_table.json'))
