"""Stress-tests the hidden judge with small automatic mistakes in correct queries.

Mutants the judge accepts are checked again with ten times as many databases. Any that
then fail are real misses. The rest are printed, to be checked by hand: some mutations
do not change the meaning.

Usage: python scripts/mutants.py           (about a minute, writes results/mutants.json)
"""
import json
import os
import random
import re
import time
from concurrent.futures import ProcessPoolExecutor

from fasterwrong.checker import Judge
from fasterwrong.families import FAMILIES
from fasterwrong.schema import DOMAINS

PER_CELL = 2


def mutants(sql, d):
    swaps = [
        (r" > ", " >= "), (r" >= ", " > "), (r" <= ", " < "), (r" < ", " <= "), (r" <> ", " = "),
        (r"\bCOUNT\(\*\)", f"COUNT({d.amt})"), (r"COUNT\(DISTINCT ", "COUNT("), (r"SELECT DISTINCT ", "SELECT "),
        (r"LEFT JOIN", "JOIN"), (r"\bUNION\b", "UNION ALL"), (r"\bMAX\(", "MIN("), (r"\bMIN\(", "MAX("),
        (r"\bSUM\(", "TOTAL("), (r"\bAVG\(", "MAX("), (r"COALESCE\(([^,()]+), 0\)", r"\1"), (r"NOT EXISTS", "EXISTS"),
        (r" IS NOT NULL", " IS NULL"), (r"\bNOT IN\b", "IN"), (r"\bAND [^()]*?(?=( AND |\)|$|\n))", ""),
        (r"(?<!WHERE )\b(\d{1,4})\b(?!')", 1), (r"(?<!WHERE )\b(\d{1,4})\b(?!')", -1),
        (r"'(\w+)'", "'zzz'"),
    ]
    seen = {sql}
    for pattern, new in swaps:
        for m in re.finditer(pattern, sql):
            if isinstance(new, int):
                text = str(max(0, int(m[1]) + new))
            else:
                text = m.expand(new)
            out = sql[: m.start()] + text + sql[m.end():]
            if out not in seen:
                seen.add(out)
                yield out
    for n in (20, 300):
        yield f"SELECT * FROM ({sql}) LIMIT {n}"


def change(a, b):
    """The differing part of two queries, with a little context."""
    a, b = " ".join(a.split()), " ".join(b.split())
    i = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    j = 0
    while j < min(len(a), len(b)) - i and a[-1 - j] == b[-1 - j]:
        j += 1
    lo = max(0, i - 25)
    return f"...{a[lo:len(a) - j + 12]}  =>  ...{b[lo:len(b) - j + 12]}"


def run(cell):
    domain, name = cell
    d, out = DOMAINS[domain], []
    judge, strong = Judge(), Judge(n_messy=300, n_large=20, n_targeted=600)
    for i in range(PER_CELL):
        item = FAMILIES[name](d, random.Random(f"mutants/{name}/{domain}/{i}"))
        for base in (item.sql, *item.correct.values()):
            for m in mutants(base, d):
                verdict = judge.verdict(domain, item.sql, m)
                if verdict == "correct":
                    verdict = "missed" if strong.verdict(domain, item.sql, m) == "wrong" else "survived"
                out.append(dict(family=name, domain=domain, verdict=verdict, original=item.sql, base=base, mutant=m))
    return out


def main():
    start = time.time()
    cells = [(d, f) for d in ("shop", "clinic", "library") for f in FAMILIES]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as pool:
        rows = [r for part in pool.map(run, cells) for r in part]
    counts = {v: sum(r["verdict"] == v for r in rows) for v in ("wrong", "error", "unknown", "missed", "survived")}
    print(len(rows), "mutants:", counts)
    shown = set()
    for r in rows:
        if r["verdict"] in ("missed", "survived", "unknown") and (r["verdict"] != "survived" or r["domain"] == "shop" or "LIMIT" in r["mutant"]):
            limit = re.search(r"LIMIT \d+$", r["mutant"])
            key = (r["family"], limit[0] if limit else change(r["base"], r["mutant"]))
            if key not in shown:
                shown.add(key)
                print(f"[{r['verdict']}] {key[0]}: {key[1]}")
    kept = [dict(verdict=r["verdict"], family=r["family"], domain=r["domain"], change=change(r["base"], r["mutant"]))
            for r in rows if r["verdict"] in ("missed", "survived", "unknown")]
    json.dump(dict(counts=counts, accepted=kept), open("results/mutants.json", "w"), indent=1)
    print(f"{time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
