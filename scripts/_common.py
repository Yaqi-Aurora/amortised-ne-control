"""Shared command-line helpers for the reproduction scripts."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('OMP_NUM_THREADS', '1')


def parser(description: str, seeds: bool = True) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--workdir', default=str(ROOT / 'runs'), help='folder for caches, checkpoints and results')
    if seeds:
        p.add_argument('--seeds', default='0,1,2', help='comma-separated training seeds')
    return p


def seeds(args: argparse.Namespace) -> list:
    return [int(s) for s in args.seeds.split(',')]
