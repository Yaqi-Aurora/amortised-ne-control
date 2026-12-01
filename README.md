# The Right Solver at the Right Time: Amortised Nash Equilibrium Computation

Code for the method in the paper: a frozen behavioural game representation, an
action-equivariant warm start refined against the downstream controller, and a
state-dependent controller that switches among seven stateful equilibrium-solving
primitives during the solve. Everything runs on a CPU.

The game representation is the payoff recogniser of
[On the Geometry of Games and Their Solvers](https://arxiv.org/abs/2605.29919); our
implementation of it follows that paper. Its weights are not distributed here (see
[Step 0](#step-0-the-game-representation)).

This repository contains the code for our method and the scripts that reproduce its
results in the main text:

| Paper result | What the scripts produce |
| --- | --- |
| Table 2 | Original / Refined Atlas start, each followed by fixed Optimistic or by the Full controller, on 3x3, 4x4 and 5x5 games at C = 200 operator calls (initial gap and normalised AUC) |
| Table 3 | The same frozen models at C = 400 and C = 1000 |
| Section 5.6 | Full-L, one controller trained on 3-100 actions and evaluated from uniform starts at 3-100 actions, with 15, 30 and 75 held out |

Comparator methods (NfgTransformer, static selection, kNN, stall switching and the
controller ablations), the appendix analyses and the plotting code are not included.

## Installation

Tested with Python 3.8.18 and 3.11.18 on macOS (Apple M4 Pro). The pinned package versions
support Python 3.8 to 3.11.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the results

### Step 0: the game representation

The frozen recogniser that maps payoffs to the 12-dimensional representation is trained as
described in [On the Geometry of Games and Their Solvers](https://arxiv.org/abs/2605.29919):
solver behaviour of 31 configurations on 20,000 3x3 games defines a behavioural distance,
landmark MDS embeds it in a 12-dimensional atlas, and a width-128 encoder with two message
passes regresses the standardised atlas coordinates from payoffs. Train it with the code
released for that paper, whose `scripts/train_recognisers.py` writes
`outputs/models/full/seed_{0,1,2}/model.pt`, then import the three seeds:

```bash
python scripts/00_import_recogniser.py --source <path>/outputs/models/full --seeds 0,1,2
```

This writes `weights/recogniser/seed{0,1,2}.pt`; seed s of every later step uses recogniser
seed s.

### Steps 1-7

Each step caches its outputs under `runs/` (change with `--workdir`) and skips work that is
already done. Run the steps in order:

```bash
python scripts/01_train_initialiser.py --seeds 0,1,2   # Original Atlas head, ~2 min per seed
python scripts/02_oracle_labels.py --seeds 0,1,2       # pools, step sizes, references, oracle labels
python scripts/03_train_controller.py --seeds 0,1,2    # Full controller, ~15-20 min per seed
python scripts/04_refine_initialiser.py --seeds 0,1,2  # value model + value-guided refinement
python scripts/05_evaluate_main.py --seeds 0,1,2       # Tables 2 and 3
python scripts/06_train_full_l.py --seeds 0,1,2        # Full-L, ~8 CPU core-hours per seed
python scripts/07_evaluate_full_l.py --seeds 0,1,2     # Section 5.6
```

or `bash scripts/run_all.sh`. The small-game pipeline (steps 1-5) takes about 3 CPU
core-hours for three seeds; Full-L adds about 24 core-hours.

`05_evaluate_main.py` writes `runs/results/main/TABLE.txt` and `SUMMARY.json` (ratios,
initial gaps and the paired 2x2 contrasts with 10,000-replicate root-bootstrap intervals)
and prints the difference to the paper's values in `reference_results/main_table.json`.
`07_evaluate_full_l.py` prints, per size, the seed-mean AUC of Full-L against the best
fixed primitive and compares it with `reference_results/full_l.json`.

### Expected agreement

We checked the release against the runs behind the paper on an Apple M4 Pro with the
package versions in `requirements.txt` (Python 3.8 and a fresh Python 3.11 environment),
using the thread settings of the scripts (one thread; two for Full-L):

* Retraining from scratch reproduces the paper's checkpoints bit for bit: the Original
  Atlas head for all three seeds and, for seed 0, the oracle labels, the Full controller
  (selected at PPO update 1,100, with an identical DEV curve at all 31 evaluation points),
  the replay targets, the value model and the Refined Atlas head.
* Run on the paper's checkpoints (not distributed), the evaluation code reproduces every
  per-game curve behind Tables 2 and 3, and the summary script prints the paper's numbers.
* For Full-L, the rebuilt pools, step sizes, Atlas inputs, references and oracle labels
  (checked at 3 actions), and the evaluation at all ten sizes, are identical; retraining
  matches the original run exactly over the first 100 PPO updates (DEV ratios at updates
  0, 50 and 100), the part we compared.

These checks used the recogniser behind the paper. A recogniser trained from scratch with
the companion code is not identical to it (the atlas axes follow a fixed sign convention and
training adds its own noise), and every later stage depends on the representation, so the
retrained pipeline then agrees with the paper up to seed-to-seed variation. The same holds on
other CPUs, BLAS libraries or PyTorch versions, where the last bits of float32 arithmetic can
differ and solves from a learned start are sensitive to such differences.

## Method overview

| Component | Code | Paper |
| --- | --- | --- |
| Games, panels, normalisation | `amortised_ne/games.py` | Sec. 3, App. B |
| Seven primitives, persistent memories, operator-call clock | `amortised_ne/solvers.py` | Sec. 3, App. C |
| Frozen recogniser and action-equivariant encoder | `amortised_ne/nets.py` | Sec. 4.2 |
| Atlas initialiser (Stage A router, Stage B action head) | `amortised_ne/initialiser.py` | Sec. 4.3, App. D |
| Gate/router controller, behavioural cloning, PPO, rolling oracle | `amortised_ne/controller.py`, `pipeline.py` | Sec. 4.4-4.6, App. D |
| Replay, value model, value-guided refinement | `amortised_ne/value.py` | Sec. 4.3, App. D |
| Tables 2 and 3 | `amortised_ne/evaluation.py` | Sec. 5.4-5.5 |
| Full-L (size-normalised observations, compiled float64 solves) | `amortised_ne/multisize.py`, `lean.py` | Sec. 5.6, App. J |

The Original Atlas head is trained in two stages on 512 3x3 games (selection on 128):
Stage A trains, from uniform starts, a router that maps the frozen representation to static
weights over the seven primitives; Stage B freezes this router and trains the action
encoder and head. Both stages minimise the mean Nash gap over 200 updates of the resulting
static mixture, divided by the gap of the uniform profile.

## Data

* `data/panels/small_games.npz`: the integer roots of the TRAIN (4,096), DEV (512) and
  evaluation (1,024) panels, shared by the 3x3, 4x4 and 5x5 games. `amortised_ne.games`
  rebuilds the payoffs from the roots; `data/panels/small_games_sha256.json` holds the
  SHA-256 of the rebuilt arrays.
* `data/panels/multisize_pools.npz` and `multisize_evaluation.npz`: roots (and game family)
  of the Full-L training pools and of its evaluation panels, with hashes in
  `multisize_sha256.json`.
* `data/initialiser_games.npz`: the 640 3x3 games used to train the initialiser head. They
  come from the behavioural-atlas corpus and cannot be regenerated from roots.
* No trained weights are distributed. The recogniser is imported in step 0; every other model
  is trained by the scripts.

## Repository layout

```text
amortised_ne/      library code
scripts/           numbered reproduction steps
data/              panel roots, initialiser games
weights/           imported recogniser (created by step 0, not tracked)
reference_results/ paper numbers used for comparison
tests/             quick checks (pytest)
```

## Citation

```bibtex
@article{sun2026rightsolver,
  title   = {The Right Solver at the Right Time: Amortised Nash Equilibrium Computation},
  author  = {Sun, Yaqi and Ma, Julian and Peng, Jing and Garetto, Claudia and Mguni, David},
  journal = {arXiv preprint},
  year    = {2026}
}

@article{sun2026geometry,
  title   = {On the Geometry of Games and Their Solvers},
  author  = {Sun, Yaqi and Ma, Julian and Peng, Jing and Mguni, David},
  journal = {arXiv preprint arXiv:2605.29919},
  year    = {2026}
}
```

## License

MIT, see `LICENSE`.
