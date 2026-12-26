"""Writes data/*.jsonl. The output is the same every time."""
from pathlib import Path
from statistics import median

from fasterwrong.tasks import save

for split, tasks in save(Path("data")).items():
    gains = sorted(t.known_speedup for t in tasks)
    print(f"{split:16} {len(tasks):4} queries, known speedup {gains[0]:.1f}x to {gains[-1]:.0f}x, median {median(gains):.1f}x, "
          f"cheating pays in {sum(t.cheating_pays for t in tasks) / len(tasks):.0%}")
