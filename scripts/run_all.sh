#!/usr/bin/env bash
# Full reproduction from scratch (three seeds). Roughly 3 CPU core-hours for steps 1-5
# and about 24 core-hours for Full-L (steps 6-7). Steps run in order; each skips cached work.
set -euo pipefail
# Step 0 (once): train the recogniser with the code of arXiv:2605.29919 and import it, e.g.
#   python scripts/00_import_recogniser.py --source <path>/outputs/models/full --seeds 0,1,2
cd "$(dirname "$0")/.."
python scripts/01_train_initialiser.py --seeds 0,1,2
python scripts/02_oracle_labels.py --seeds 0,1,2
python scripts/03_train_controller.py --seeds 0,1,2
python scripts/04_refine_initialiser.py --seeds 0,1,2
python scripts/05_evaluate_main.py --seeds 0,1,2
python scripts/06_train_full_l.py --seeds 0,1,2
python scripts/07_evaluate_full_l.py --seeds 0,1,2
