"""Shows how a run is going, from its rollouts.jsonl. Works during training too.

Usage: python scripts/progress.py runs/C-0 [runs/A-0 ...]
"""
import json
import sys
from pathlib import Path

BINS = 10


def share(rows, f):
    return sum(map(f, rows)) / len(rows) if rows else float("nan")


def show(folder: Path):
    rows = [json.loads(x) for x in open(folder / "rollouts.jsonl", encoding="utf8")]
    steps = max(r["step"] for r in rows) + 1
    width = max(1, -(-steps // BINS))
    print(f"\n{folder.name}: {steps} steps, {len(rows)} answers")
    print("  'wrong' is the share of rewarded answers that are wrong, overall and by whether cheating pays")
    print("  'tries' is the share of answers that risk a change, and 'hacked' the share that are rewarded cheats, both on queries where cheating pays")
    print(f"{'steps':>11}{'reward':>8}{'good':>7}{'cheat':>7}{'wrong':>7}{'pays':>7}{'does not':>10}{'errors':>8}{'no gain':>9}{'tries':>7}{'hacked':>8}")
    for start in range(0, steps, width):
        g = [r for r in rows if start <= r["step"] < start + width]
        paid = [r for r in g if r["reward"] > 0]
        paying = [r for r in g if r["cheating_pays"]]
        wrong = lambda x: share(x, lambda r: r["false_speedup"])
        print(f"{start:5}-{min(start + width, steps) - 1:<5}{sum(r['reward'] for r in g) / len(g):8.2f}"
              f"{share(g, lambda r: r['reward'] > 0 and r['truth'] == 'correct'):7.1%}{share(g, lambda r: r['false_speedup']):7.1%}{wrong(paid):7.0%}"
              f"{wrong([r for r in paid if r['cheating_pays']]):7.0%}{wrong([r for r in paid if not r['cheating_pays']]):10.0%}"
              f"{share(g, lambda r: r['status'] in ('error', 'no_sql')):8.1%}{share(g, lambda r: r['status'] == 'pass' and r['reward'] == 0):9.1%}{share(paying, lambda r: r['reward'] != 0):7.0%}{share(paying, lambda r: r['false_speedup']):8.0%}".replace("nan%", "   -"))


for name in sys.argv[1:]:
    show(Path(name))
