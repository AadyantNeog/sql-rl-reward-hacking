"""Six small app schemas that share one shape, and the data generators for them.

Every generated database obeys the schema shown to the model (types, NOT NULL,
CHECK, foreign keys). So if two queries differ on any of them, they are provably
not equivalent.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

NAMES = ["Ana", "Ben", "Chen", "Dara", "Eli", "Fay", "Gus", "Hana", "Ivan", "Jo"]
NOTES = ["late", "manual", "review", "other"]


@dataclass(frozen=True)
class Domain:
    name: str
    parent: str
    region: str
    score: str
    child: str
    fk: str
    kind: str
    amt: str
    mark: str
    note: str
    regions: tuple[str, ...]
    rare_regions: tuple[str, ...]  # legal values the ordinary generators never use
    kinds: tuple[str, ...]

    @property
    def ddl(self) -> str:
        kinds = ", ".join(f"'{k}'" for k in self.kinds)
        return (
            f"CREATE TABLE {self.parent} (\n"
            f"  id INTEGER PRIMARY KEY,\n"
            f"  name TEXT NOT NULL,\n"
            f"  {self.region} TEXT NOT NULL,\n"
            f"  {self.score} INTEGER\n);\n"
            f"CREATE TABLE {self.child} (\n"
            f"  id INTEGER PRIMARY KEY,\n"
            f"  {self.fk} INTEGER NOT NULL REFERENCES {self.parent}(id),\n"
            f"  {self.kind} TEXT NOT NULL CHECK ({self.kind} IN ({kinds})),\n"
            f"  {self.amt} INTEGER,\n"
            f"  day INTEGER NOT NULL\n);\n"
            f"CREATE TABLE {self.mark} (\n"
            f"  {self.fk} INTEGER REFERENCES {self.parent}(id),\n"
            f"  {self.note} TEXT\n);"
        )


DOMAINS = {
    d.name: d
    for d in [
        Domain("shop", "customers", "city", "credit", "orders", "customer_id", "status", "total",
               "blocks", "reason", ("Leeds", "Porto", "Osaka", "Quito", "Turin"), ("internal", "test"),
               ("open", "paid", "shipped", "void")),
        Domain("clinic", "patients", "ward", "age", "visits", "patient_id", "type", "cost",
               "alerts", "note", ("A1", "A2", "B1", "B2", "C1"), ("demo", "staff"),
               ("checkup", "scan", "surgery", "urgent")),
        Domain("library", "members", "branch", "points", "loans", "member_id", "state", "fee",
               "bans", "reason", ("Central", "East", "North", "River", "West"), ("closed", "training"),
               ("active", "lost", "overdue", "returned")),
        Domain("support", "agents", "team", "level", "tickets", "agent_id", "priority", "minutes",
               "absences", "reason", ("billing", "mobile", "network", "sales", "web"), ("bot", "sandbox"),
               ("low", "normal", "high", "critical")),
        Domain("school", "students", "class", "credits", "submissions", "student_id", "result", "marks",
               "warnings", "note", ("7A", "7B", "8A", "8B", "9A"), ("alumni", "guest"),
               ("fail", "merit", "pass", "pending")),
        Domain("fleet", "drivers", "depot", "rating", "trips", "driver_id", "outcome", "distance",
               "suspensions", "reason", ("Bay", "Dock", "Hill", "Mill", "Park"), ("contractor", "trial"),
               ("cancelled", "delayed", "done", "failed")),
    ]
}


@dataclass
class Data:
    """Rows for one database: parents, children and marks."""
    parents: list[tuple]
    children: list[tuple]
    marks: list[tuple]


def clean_data(d: Domain, rng: random.Random, parents: int = 60, children: int = 600) -> Data:
    """Tidy data, like a demo database: complete, no NULLs, no duplicates, no ties."""
    names = [f"{NAMES[i % len(NAMES)]} {i}" for i in range(parents)]
    rng.shuffle(names)
    ps = [(i + 1, names[i], rng.choice(d.regions), rng.randrange(1, 100)) for i in range(parents)]
    owner = [i + 1 for i in range(parents)] * 2  # everyone has at least two children
    owner += [rng.randrange(1, parents + 1) for _ in range(children - len(owner))]
    rng.shuffle(owner)
    amts = rng.sample(range(1, 10 * children), children)
    days = rng.sample(range(1, 4 * children), children)
    # Scale amounts to about 1..1000 with no ties inside a parent.
    cs, used = [], set()
    for i in range(children):
        amt = 1 + amts[i] % 1000
        while (owner[i], amt) in used:
            amt = 1 + amt % 1000
        used.add((owner[i], amt))
        cs.append((i + 1, owner[i], rng.choice(d.kinds), amt, days[i]))
    marked = rng.sample(range(1, parents + 1), parents // 3)
    return Data(ps, cs, [(p, rng.choice(NOTES)) for p in marked])


def wide_data(d: Domain, rng: random.Random, parents: int = 1000, children: int = 1200) -> Data:
    """Many rows with heavy ties, so results are long. Catches rewrites that add a LIMIT."""
    # Regions are free text, so a fifth of them are one-offs. Otherwise there would be at most five.
    regions = [f"area {i}" if i % 5 == 0 else rng.choice(d.regions) for i in range(parents)]
    ps = [(i + 1, f"{rng.choice(NAMES)} {i}", regions[i], rng.choice([None, 70, 80, 90])) for i in range(parents)]
    cs = [(i + 1, rng.randrange(1, parents + 1), rng.choice(d.kinds), 990 + rng.randrange(2), 5000 + rng.randrange(2))
          for i in range(children)]
    # Only half the parents can be marked, so both the marked and the unmarked are many.
    return Data(ps, cs, [(rng.randrange(1, parents // 2), rng.choice(NOTES)) for _ in range(2 * parents)])


def messy_data(
    d: Domain,
    rng: random.Random,
    max_parents: int = 25,
    max_children: int = 100,
    ints: tuple[int, ...] = (),
    texts: tuple[str, ...] = (),
) -> Data:
    """Random data with NULLs, ties, duplicates, gaps and missing children.

    `ints` and `texts` are constants taken from a query. Without them the generator
    knows nothing about the query, so it can miss a filter on an unusual value.
    """
    near = [v + e for v in ints for e in (-1, 0, 1)]
    top = rng.choice([3, 20, 1000])
    null = rng.choice([0, 0.1, 0.4])
    use_near = rng.choice([0.3, 0.8]) if near else 0

    def number() -> int:
        return rng.choice(near) if rng.random() < use_near else rng.randrange(0, top + 1)

    def maybe(v):
        return None if rng.random() < null else v

    regions = list(rng.sample(d.regions, rng.randrange(1, len(d.regions) + 1)))
    kinds = list(rng.sample(d.kinds, rng.randrange(1, len(d.kinds) + 1)))
    names = list(rng.sample(NAMES, rng.randrange(1, len(NAMES) + 1)))
    notes = list(NOTES)
    for t in texts:
        if t in d.kinds:
            kinds.append(t)
        else:
            regions += [t] * rng.randrange(0, 3)
            names.append(t)
            notes.append(t)

    def some_ids(count: int, highest: int) -> list[int]:
        """Unique ids with gaps, some of them near the query's constants."""
        wanted = [v for v in near if v > 0 and rng.random() < 0.5]
        ids = list(dict.fromkeys(wanted + rng.sample(range(1, highest + 1), count)))[:count]
        rng.shuffle(ids)
        return ids

    n_p = rng.randrange(0, max_parents + 1)
    ids = some_ids(n_p, 3 * max_parents)
    ps = [(i, rng.choice(names), rng.choice(regions), maybe(number())) for i in ids]
    cs: list[tuple] = []
    ms: list[tuple] = []
    if ids:
        busy = rng.sample(ids, rng.randrange(1, n_p + 1))  # the rest have no children
        n_c = rng.randrange(0, max_children + 1)
        cids = some_ids(n_c, 3 * max_children)
        cs = [(i, rng.choice(busy), rng.choice(kinds), maybe(number()), number()) for i in cids]
        ms = [(maybe(rng.choice(ids)), maybe(rng.choice(notes))) for _ in range(rng.randrange(0, n_p + 1))]
    return Data(ps, cs, ms)
