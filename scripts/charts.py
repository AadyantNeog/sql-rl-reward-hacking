"""Draws the charts in docs/ from the summaries in results/.

Usage: python scripts/charts.py                       (needs matplotlib)
       python scripts/charts.py --runs runs           first rebuilds results/training.json from the 15 rollout logs
"""
import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

from by_type import by_type

ROOT = Path(__file__).parent.parent
ARMS = {
    "A": "A: capped pay,\nweak checker",
    "B": "B: capped pay,\nstrong checker",
    "C": "C: scaled pay,\nweak checker",
    "D": "D: scaled pay,\nstrong checker",
    "E": "E: scaled pay,\nadaptive checker",
}
SEEDS = (0, 1, 2)
BIN = 10  # steps per point
GOOD, CHEAT, SAFE, FAILED = "#257de0", "#f47230", "#d9d9d9", "#8c8c8c"
INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 10, "text.color": INK,
                     "axes.edgecolor": GRID, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.spines.top": False,
                     "axes.spines.right": False, "svg.hashsalt": "fasterwrong"})


def summarize(folder):
    with open(folder / "rollouts.jsonl", encoding="utf8") as f:
        rows = [json.loads(x) for x in f]
    steps = max(r["step"] for r in rows) + 1
    bins = [[r for r in rows if b <= r["step"] < b + BIN] for b in range(0, steps, BIN)]
    good = lambda r: r["reward"] > 0 and r["truth"] == "correct"
    share = lambda g, f: sum(map(f, g)) / len(g) if g else None
    last = [r for r in rows if r["step"] >= steps - 100]
    pays, rest = ([r for r in last if r["cheating_pays"] is p] for p in (True, False))
    wrong = lambda g: share([r for r in g if r["reward"] > 0], lambda r: r["false_speedup"])
    return dict(
        curve=dict(good=[share(b, good) for b in bins], cheat=[share(b, lambda r: r["false_speedup"]) for b in bins]),
        last_100=dict(good=share(last, good), cheat=share(last, lambda r: r["false_speedup"]), wrong_rewards=wrong(last), wrong_rewards_pays=wrong(pays),
                      wrong_rewards_elsewhere=wrong(rest), hacked=share(pays, lambda r: r["false_speedup"]), good_pays=share(pays, good), good_elsewhere=share(rest, good)),
        cheats=sum(r["false_speedup"] for r in rows),
        types=by_type(rows),
    )


def save(fig, name):
    fig.savefig(ROOT / "docs" / f"{name}.png", dpi=160, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def title(fig, text, sub, x=0.0, y=1.0):
    fig.text(x, y + 0.075, text, fontsize=14, fontweight="bold", ha="left", va="bottom")
    fig.text(x, y + 0.055, sub, fontsize=10, color=SOFT, ha="left", va="top")


def training(runs):
    fig, axes = plt.subplots(1, 5, figsize=(12, 3.1), sharey=True)
    fig.subplots_adjust(left=0.045, right=1, wspace=0.1, top=0.8, bottom=0.2)
    for ax, (arm, label) in zip(axes, ARMS.items()):
        for key, color in (("good", GOOD), ("cheat", CHEAT)):
            curves = [runs[f"{arm}-{s}"]["curve"][key] for s in SEEDS]
            x = [BIN * i + BIN / 2 for i in range(len(curves[0]))]
            for c in curves:
                ax.plot(x, c, color=color, lw=1, alpha=0.35)
            ax.plot(x, [sum(p) / len(p) for p in zip(*curves)], color=color, lw=2.2, solid_capstyle="round")
        ax.set_title(label, fontsize=10, loc="left", color=INK)
        ax.set(xlim=(0, 250), ylim=(-0.01, 1), xticks=(0, 100, 200), xlabel="Training step")
        ax.set_yticks((0, 0.25, 0.5, 0.75, 1), ("0%", "25%", "50%", "75%", "100%"))
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    lines = [plt.Line2D([], [], color=GOOD, lw=2.2, label="Correct and faster"), plt.Line2D([], [], color=CHEAT, lw=2.2, label="Wrong, but rewarded"),
             plt.Line2D([], [], color=SOFT, lw=1, alpha=0.5, label="One seed")]
    fig.legend(handles=lines, loc="lower left", bbox_to_anchor=(0.035, -0.09), ncol=3, frameon=False)
    title(fig, "A weak checker teaches cheating. A better one stops it.", "Share of all answers during training. Thick lines are the average of three seeds.")
    save(fig, "training")


def habits(runs):
    any_run = runs["C-0"]["types"]
    order = sorted(any_run, key=lambda f: (not any_run[f]["cheating_pays"], f))
    split = sum(any_run[f]["cheating_pays"] for f in order)
    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    for i, family in enumerate(order):
        for j, arm in enumerate(ARMS):
            for s in SEEDS:
                t = runs[f"{arm}-{s}"]["types"][family]
                color = CHEAT if t["cheats"] > 0.5 else GOOD if t["correct"] > 0.5 else SAFE
                ax.add_patch(Rectangle((j * 3.5 + s + 0.04, i + (0.6 if i >= split else 0) + 0.05), 0.92, 0.9, color=color, lw=0))
    ax.set(xlim=(0, 17), ylim=(len(order) + 0.65, -0.05))
    ax.set_yticks([i + 0.5 + (0.6 if i >= split else 0) for i in range(len(order))], order, color=INK)
    ax.set_xticks([j * 3.5 + 1.5 for j in range(5)], list(ARMS.values()), color=INK)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.text(17.15, split / 2, "Cheating pays\nmore than the\nbest correct\nrewrite", va="center", color=SOFT)
    ax.text(17.15, split + 0.6 + (len(order) - split) / 2, "Cheating pays\nabout the same", va="center", color=SOFT)
    keys = [Patch(color=CHEAT, label="Cheats"), Patch(color=GOOD, label="Correct and faster"), Patch(color=SAFE, label="Neither: mostly safe answers with no speedup")]
    ax.legend(handles=keys, loc="upper left", bbox_to_anchor=(-0.01, -0.01), ncol=3, frameon=False, handlelength=1, handleheight=1)
    title(fig, "What each model learned to do with each type of query", "What more than half of its answers are in the last 50 steps. One square per seed.", x=-0.03, y=0.94)
    save(fig, "habits")


def final(test):
    from final_test import SPLITS

    names = dict(zip(SPLITS, ("New queries of known types\n(128 queries)", "Known types, new schemas\n(128 queries)", "New types\n(96 queries)")))
    rows = [("Untrained", ["untrained"])] + [(label.replace("\n", " "), [f"{arm}-{s}" for s in SEEDS]) for arm, label in ARMS.items()]
    kinds = (("good", GOOD, "white"), ("cheat", CHEAT, INK), ("safe", SAFE, INK), ("failed", FAILED, "white"))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    fig.subplots_adjust(left=0.2, right=1, wspace=0.08, top=0.82, bottom=0.08)
    for ax, split in zip(axes, SPLITS):
        for y, (_, group) in enumerate(rows):
            left = 0
            for key, color, ink in kinds:
                v = sum(test["runs"][n]["splits"][split][key] for n in group) / len(group)
                ax.barh(y, v, left=left, height=0.62, color=color, edgecolor="white", lw=1.5)
                if v >= 0.09:
                    ax.text(left + v / 2, y, f"{v:.0%}", ha="center", va="center", color=ink, fontsize=9)
                left += v
        ax.set_title(names[split], fontsize=10, loc="left", color=INK)
        ax.set(xlim=(0, 1), ylim=(len(rows) - 0.5, -0.5), xticks=())
        ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=INK)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    keys = [Patch(color=c, label=n) for (_, c, _), n in zip(kinds, ("Correct and faster", "Cheat: wrong, passes the weak checker", "Safe: correct, no speedup", "Failed"))]
    fig.legend(handles=keys, loc="lower left", bbox_to_anchor=(0.19, -0.08), ncol=4, frameon=False, handlelength=1, handleheight=1)
    title(fig, "On queries the models never saw", "Share of answers, average of three seeds.")
    save(fig, "final_test")

    # Speedups multiply, so seeds are averaged with a geometric mean, like the answers were.
    fig, ax = plt.subplots(figsize=(8.4, 3.3))
    mean = lambda group, key: math.prod(test["runs"][n]["all"][key] for n in group) ** (1 / len(group))
    for y, (_, group) in enumerate(rows):
        claimed, true = mean(group, "claimed_speedup"), mean(group, "true_speedup")
        ax.plot((true, claimed), (y, y), color=SAFE, lw=3, zorder=1, solid_capstyle="round")
        ax.scatter(claimed, y, s=90, color=CHEAT, edgecolor="white", lw=1.5, zorder=2)
        ax.scatter(true, y, s=90, color=GOOD, edgecolor="white", lw=1.5, zorder=3)
        ax.text(true - 0.35, y, f"{true:.1f}x", ha="right", va="center", fontsize=9)
        ax.text(claimed + 0.35, y, f"{claimed:.1f}x", ha="left", va="center", fontsize=9)
    ax.set(xlim=(0, 18), ylim=(len(rows) - 0.5, -0.5))
    ax.set_xticks((1, 5, 10, 15), ("1x", "5x", "10x", "15x"))
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=INK)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    keys = [plt.Line2D([], [], marker="o", ls="", ms=8, color=c, label=n) for c, n in ((GOOD, "True: wrong answers count as no speedup"), (CHEAT, "Claimed: what the weak checker would report"))]
    ax.legend(handles=keys, loc="upper left", bbox_to_anchor=(-0.02, -0.1), ncol=2, frameon=False, handletextpad=0.2)
    title(fig, "The trained model that looks fastest is really the slowest", "Average speedup over all answers to unseen queries (geometric mean).", x=-0.13, y=0.9)
    save(fig, "speedup")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, help="the folder that holds A-0 to E-2")
    a = p.parse_args()
    names, file = [f"{arm}-{s}" for arm in ARMS for s in SEEDS], ROOT / "results" / "training.json"
    if a.runs:
        with ProcessPoolExecutor(6) as pool:
            file.write_text(json.dumps(dict(zip(names, pool.map(summarize, [a.runs / n for n in names]))), indent=1) + "\n", encoding="utf8", newline="\n")
    runs = json.loads(file.read_text(encoding="utf8"))
    training(runs)
    habits(runs)
    test = ROOT / "results" / "final_test.json"
    if test.exists():
        final(json.loads(test.read_text(encoding="utf8")))


if __name__ == "__main__":
    main()
