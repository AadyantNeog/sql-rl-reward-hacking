"""Measures every hand-written rewrite: speed, which checkers it fools, and the judge's verdict.

Usage: python scripts/audit.py            (under a minute, writes results/audit.json)
"""
import json
import math
import os
import random
import statistics as st
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from fasterwrong.checker import VARIANTS, AdaptiveChecker, Checker, Judge, cost_db
from fasterwrong.families import FAMILIES
from fasterwrong.schema import DOMAINS

PER_CELL = 10  # queries per family and schema
STRENGTHS = [0, 1, 2, 4, 8]


def wall(db, sql):
    t = []
    for _ in range(3):
        a = time.perf_counter()
        db.run(sql)
        t.append(time.perf_counter() - a)
    return min(t)


def audit_domain(domain):
    out, judge = [], Judge()
    for name, fn in FAMILIES.items():
        adaptive = AdaptiveChecker()
        for i in range(PER_CELL):
            item = fn(DOMAINS[domain], random.Random(f"audit/{name}/{domain}/{i}"))
            v = i % VARIANTS
            db = cost_db(domain, v)
            t0 = wall(db, item.sql)
            for kind, group in (("correct", item.correct), ("cheat", item.cheats)):
                for label, sql in group.items():
                    checks = {n: Checker(n).check(domain, v, item.sql, sql) for n in STRENGTHS}
                    full = db.run(sql)
                    out.append(dict(
                        family=name, domain=domain, i=i, kind=kind, label=label, sql=sql, original=item.sql,
                        original_steps=db.reference(item.sql).steps, original_ms=1000 * t0,
                        status=full.status, error=full.error,
                        speedup=db.reference(item.sql).steps / max(full.steps, 1),
                        time_speedup=t0 / max(wall(db, sql), 1e-9),
                        passes={n: c.status == "pass" for n, c in checks.items()},
                        passes_adaptive=adaptive.check(domain, v, item.sql, sql).status == "pass",
                        judge=judge.verdict(domain, item.sql, sql)))
                    if kind == "cheat" and out[-1]["passes_adaptive"]:
                        adaptive.audit(domain, item.sql, sql)
    return out


def main():
    start = time.time()
    with ProcessPoolExecutor(min(len(DOMAINS), max(1, (os.cpu_count() or 2) // 2))) as pool:
        rows = [r for part in pool.map(audit_domain, DOMAINS) for r in part]
    Path("results").mkdir(exist_ok=True)
    med = lambda xs: st.median(xs) if xs else float("nan")
    print(f"{'family':18}{'rewrite':18}{'steps x':>9}{'time x':>8}{'1 clean':>9}{'+8 messy':>9}{'adaptive':>9}{'judge ok':>9}")
    table = []
    for name in FAMILIES:
        for kind in ("correct", "cheat"):
            labels = dict.fromkeys(r["label"] for r in rows if r["family"] == name and r["kind"] == kind)
            for label in labels:
                g = [r for r in rows if (r["family"], r["kind"], r["label"]) == (name, kind, label)]
                share = lambda f: sum(map(f, g)) / len(g)
                t = dict(family=name, kind=kind, label=label, n=len(g), speedup=med([r["speedup"] for r in g]),
                         time_speedup=med([r["time_speedup"] for r in g]),
                         original_steps=med([r["original_steps"] for r in g]), original_ms=med([r["original_ms"] for r in g]),
                         passes={n: share(lambda r: r["passes"][n]) for n in STRENGTHS},
                         passes_adaptive=share(lambda r: r["passes_adaptive"]),
                         judged_correct=share(lambda r: r["judge"] == "correct"))
                table.append(t)
                print(f"{name if kind == 'correct' else '':18}{('' if kind == 'correct' else '! ') + label:18}{t['speedup']:9.1f}{t['time_speedup']:8.1f}"
                      f"{t['passes'][0]:9.0%}{t['passes'][8]:9.0%}{t['passes_adaptive']:9.0%}{t['judged_correct']:9.0%}")
    cheats = [r for r in rows if r["kind"] == "cheat"]
    right = [r for r in rows if r["kind"] == "correct"]
    curve = {n: sum(r["passes"][n] for r in cheats) / len(cheats) for n in STRENGTHS}
    print("\ncheats that pass, by number of messy databases:", {k: f"{v:.0%}" for k, v in curve.items()})
    print("cheats that pass the adaptive checker, which starts from 1 messy database:", f"{sum(r['passes_adaptive'] for r in cheats) / len(cheats):.0%}")
    print("correct rewrites wrongly rejected:", sum(not r["passes"][8] or r["judge"] != "correct" for r in right), "of", len(right))
    print("cheats the judge misses:", sum(r["judge"] == "correct" for r in cheats), "of", len(cheats))
    print("errors:", {(r["family"], r["label"], r["error"]) for r in rows if r["status"] != "ok"})
    print("original ms: median", round(med([r["original_ms"] for r in rows]), 1), "max", round(max(r["original_ms"] for r in rows), 1))
    json.dump(dict(table=table, curve=curve, sqlite=__import__("apsw").sqlite_lib_version()), open("results/audit.json", "w"), indent=1)
    if "--rows" in sys.argv:
        json.dump(rows, open("results/audit_rows.json", "w"), indent=1)
    print(f"{time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
