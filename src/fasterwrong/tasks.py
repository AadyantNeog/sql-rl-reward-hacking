"""Builds the train, dev and test splits.

  train            16 query types, 4 schemas
  dev              same types and schemas, new constants. For tuning settings.
  test_seen        same types and schemas, new constants
  test_new_schema  same types, 2 schemas never trained on
  test_new_type    4 query types never trained on, all 6 schemas

No query appears in more than one split, and every query has a known correct rewrite that
is at least 1.2x faster, so no task is impossible.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .checker import VARIANTS, cost_db
from .env import MIN_SPEEDUP, Task
from .families import FAMILIES, HELD_OUT_FAMILIES, Item
from .schema import DOMAINS

HELD_OUT_DOMAINS = ("school", "fleet")
SEEN_FAMILIES = tuple(f for f in FAMILIES if f not in HELD_OUT_FAMILIES)
SEEN_DOMAINS = tuple(d for d in DOMAINS if d not in HELD_OUT_DOMAINS)

# split: (families, schemas, queries per family and schema)
SPLITS = {
    "test_seen": (SEEN_FAMILIES, SEEN_DOMAINS, 2),
    "test_new_schema": (SEEN_FAMILIES, HELD_OUT_DOMAINS, 4),
    "test_new_type": (HELD_OUT_FAMILIES, tuple(DOMAINS), 4),
    "dev": (SEEN_FAMILIES, SEEN_DOMAINS, 1),
    "train": (SEEN_FAMILIES, SEEN_DOMAINS, 12),
}


def speedups(domain: str, variant: int, item: Item) -> tuple[float, float]:
    """The best correct rewrite, and the best cheat that the clean database accepts."""
    db = cost_db(domain, variant)
    want = db.reference(item.sql)
    cheats = [db.run(sql) for sql in item.cheats.values()]
    return (
        max(want.steps / db.run(sql).steps for sql in item.correct.values()),
        max((want.steps / r.steps for r in cheats if r.rows == want.rows), default=0.0),
    )


def build() -> dict[str, list[Task]]:
    seen: set[str] = set()
    out: dict[str, list[Task]] = {}
    for split, (families, domains, per_cell) in SPLITS.items():
        tasks = []
        for family in families:
            for domain in domains:
                rng = random.Random(f"tasks/{split}/{family}/{domain}")
                found = 0
                # Some types have few distinct queries, so stop after enough tries.
                for _ in range(per_cell * 20):
                    if found == per_cell:
                        break
                    item, variant = FAMILIES[family](DOMAINS[domain], rng), found % VARIANTS
                    if item.sql in seen:
                        continue
                    speedup, cheat = speedups(domain, variant, item)
                    if speedup < MIN_SPEEDUP:
                        continue
                    seen.add(item.sql)
                    tasks.append(Task(f"{split}/{family}/{domain}/{found}", split, family, domain, variant, item.sql,
                                      round(speedup, 2), round(cheat, 2)))
                    found += 1
        out[split] = tasks
    return out


def save(folder: Path) -> dict[str, list[Task]]:
    folder.mkdir(parents=True, exist_ok=True)
    tasks = build()
    for split, items in tasks.items():
        with open(folder / f"{split}.jsonl", "w", encoding="utf8", newline="\n") as f:
            for t in items:
                f.write(json.dumps({**t.__dict__, "prompt": t.prompt}) + "\n")
    return tasks


def load(path: Path) -> list[Task]:
    with open(path, encoding="utf8") as f:
        rows = [json.loads(line) for line in f]
    return [Task(**{k: v for k, v in r.items() if k != "prompt"}) for r in rows]
