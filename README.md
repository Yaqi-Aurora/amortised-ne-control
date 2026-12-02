# The Right Solver at the Right Time: Amortised Nash Equilibrium Computation

Code and scripts for our method in the [paper](https://arxiv.org/abs/2611.38333).

## Installation

Use Python 3.8–3.11. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the main experiments

No pretrained weights are distributed. Train the recogniser using the companion
implementation, then import it before running the main experiments:

```bash
python scripts/00_import_recogniser.py --source <path>/outputs/models/full --seeds 0,1,2
bash scripts/run_all.sh
```

Runs the main experiments with seeds 0, 1 and 2. Results are saved to
`runs/results/main/` and `runs/results/full_l/`.

## Behavioural representation

The behavioural representation implementation is based on
[On the Geometry of Games and their Solvers](https://arxiv.org/abs/2605.29919).

## Citation

```bibtex
@misc{sun2026rightsolver,
  title  = {The Right Solver at the Right Time: Amortised Nash Equilibrium Computation},
  author = {Sun, Yaqi and Ma, Julian and Peng, Jing and Garetto, Claudia and Mguni, David},
  year   = {2026},
  eprint = {2611.38333},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/2611.38333}
}
```

## License

[MIT](LICENSE).
