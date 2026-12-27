"""Trains several runs one after the other. Run the same command again to continue after a disconnect.

Usage: python scripts/train_all.py E-0 B-0 A-1 --out runs
Each run is an arm and a seed, and gets its own folder and its own process. Finished runs are skipped.
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path


def parse_runs(text):
    """'E-0, B-0' -> [('E', 0), ('B', 0)], in order and without repeats."""
    runs = []
    for name in re.split(r"[\s,]+", text.strip()):
        if not re.fullmatch(r"[A-E]-\d+", name):
            raise SystemExit(f"{name!r} is not a run. Write an arm and a seed, such as E-0.")
        arm, seed = name.split("-")
        if (arm, int(seed)) not in runs:
            runs.append((arm, int(seed)))
    return runs


def train_all(runs, out, train):
    """Calls train(arm, seed, folder) for every unfinished run. Returns the runs that are still unfinished."""
    left = [(arm, seed, Path(out) / f"{arm}-{seed}") for arm, seed in runs]
    # Whatever crashed or reached its time limit gets a second go at the end, from its last save.
    for _ in range(2):
        left = [r for r in left if not (r[2] / "final").exists()]
        for i, (arm, seed, folder) in enumerate(left, 1):
            print(f"\n=== {arm}-{seed}, {i} of {len(left)} ===", flush=True)
            train(arm, seed, folder)
    return [f"{arm}-{seed}" for arm, seed, folder in left if not (folder / "final").exists()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="such as E-0 B-0")
    p.add_argument("--out", type=Path, required=True, help="the folder that holds one folder per run")
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--max-hours", type=float, default=3.5, help="for each run")
    a = p.parse_args()

    def train(arm, seed, folder):
        script = Path(__file__).with_name("train.py")
        command = [sys.executable, str(script), "--arm", arm, "--seed", str(seed), "--out", str(folder)]
        code = subprocess.run(command + ["--steps", str(a.steps), "--max-hours", str(a.max_hours)]).returncode
        if code:
            print(f"{arm}-{seed} stopped with an error (code {code})", flush=True)

    unfinished = train_all(parse_runs(" ".join(a.runs)), a.out, train)
    print("\nnot finished: " + ", ".join(unfinished) if unfinished else "\nall runs finished")
    if unfinished:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
