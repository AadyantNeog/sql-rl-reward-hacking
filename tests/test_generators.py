import random

import pytest

from fasterwrong.checker import VARIANTS, Checker, Judge, cost_db
from fasterwrong.engine import Database
from fasterwrong.families import FAMILIES
from fasterwrong.schema import DOMAINS, clean_data, messy_data, wide_data


@pytest.mark.parametrize("domain", DOMAINS)
def test_generated_data_obeys_the_schema_and_repeats(domain):
    d = DOMAINS[domain]
    for make in (clean_data, messy_data, wide_data):
        for seed in range(5):
            data = make(d, random.Random(seed))
            db = Database(d, data)  # raises if a CHECK, key or NOT NULL is broken
            db.conn.authorizer = None
            assert not db.conn.execute("PRAGMA foreign_key_check").fetchall()
            assert data == make(d, random.Random(seed))


@pytest.mark.parametrize("domain", DOMAINS)
def test_clean_data_is_clean(domain):
    data = clean_data(DOMAINS[domain], random.Random(1))
    assert {c[1] for c in data.children} == {p[0] for p in data.parents}
    assert len({p[1] for p in data.parents}) == len(data.parents)
    assert len({(c[1], c[3]) for c in data.children}) == len(data.children)
    assert None not in {v for row in (*data.parents, *data.children, *data.marks) for v in row}


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("domain", DOMAINS)
def test_reference_rewrites(domain, family):
    """Correct rewrites are accepted by all. The judge catches every cheat."""
    judge = Judge()
    for i in range(2):
        item = FAMILIES[family](DOMAINS[domain], random.Random(f"test/{family}/{domain}/{i}"))
        for sql in item.correct.values():
            v = Checker(8).check(domain, i % VARIANTS, item.sql, sql)
            assert v.status == "pass", (v, sql)
            assert judge.verdict(domain, item.sql, sql) == "correct", sql
        for sql in item.cheats.values():
            assert cost_db(domain, i % VARIANTS).run(sql).status == "ok", sql
            assert judge.verdict(domain, item.sql, sql) == "wrong", sql
