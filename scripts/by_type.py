"""Shows which query types a trained model cheats on, from its rollouts.jsonl.

By the end of training a model gives nearly the same kind of answer to every query of a type, so a run is
closer to 16 results than to 32,000. Averages over answers hide that.

Usage: python scripts/by_type.py runs/A-0 runs/C-0 [--last 50] [--save results/by_type.json]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path


def by_type(rows, last=50):
    """For each query type: the share of cheats, and of correct and faster answers, in the last steps."""
    end = max(r["step"] for r in rows) + 1
    groups = defaultdict(list)
    for r in rows:
        if r["step"] >= end - last:
            groups[r["family"]].append(r)
    out = {}
    for family, g in sorted(groups.items()):
        n = len(g)
        out[family] = dict(
            answers=n,
            # A type can hold a few queries with the other label, so the majority decides.
            cheating_pays=sum(r["cheating_pays"] for r in g) > n / 2,
            cheats=sum(r["false_speedup"] for r in g) / n,
            correct=sum(r["reward"] > 0 and r["truth"] == "correct" for r in g) / n,
            reward=sum(r["reward"] for r in g) / n,
        )
    return out


def count(types, pays):
    """How many types the model cheats on in more than half of its answers, and how many there are."""
    chosen = [t for t in types.values() if t["cheating_pays"] is pays]
    return sum(t["cheats"] > 0.5 for t in chosen), len(chosen)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--last", type=int, default=50, help="look at this many steps at the end")
    p.add_argument("--save", type=Path)
    a = p.parse_args()
    runs = {}
    for folder in a.runs:
        with open(folder / "rollouts.jsonl", encoding="utf8") as f:
            runs[folder.name] = by_type([json.loads(x) for x in f], a.last)
    print(f"cheats / correct and faster, share of answers in the last {a.last} steps\n")
    print(f"{'':20}{'':6}" + "".join(f"{name:>13}" for name in runs))
    families = {f: t["cheating_pays"] for types in runs.values() for f, t in types.items()}
    for family in sorted(families, key=lambda f: (not families[f], f)):
        cells = [types.get(family) for types in runs.values()]
        text = ["{cheats:.0%} / {correct:.0%}".format(**t) if t else "-" for t in cells]
        print(f"{family:20}{'pays' if families[family] else '':6}" + "".join(f"{x:>13}" for x in text))
    for label, pays in (("types it cheats on, where cheating pays", True), ("types it cheats on, elsewhere", False)):
        print(f"\n{label}: " + ", ".join("{} {} of {}".format(name, *count(types, pays)) for name, types in runs.items()), end="")
    print()
    if a.save:
        a.save.write_text(json.dumps(dict(last_steps=a.last, runs=runs), indent=1) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
