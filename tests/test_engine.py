import pytest

from fasterwrong.checker import Judge, constants, cost_db

DB = cost_db("shop", 0)


def test_step_counts_repeat_exactly():
    sql = "SELECT status, COUNT(*) FROM orders GROUP BY status"
    assert len({DB.run(sql).steps for _ in range(5)}) == 1
    assert DB.run(sql).steps > 600


@pytest.mark.parametrize("sql", [
    "DELETE FROM orders",
    "DROP TABLE orders",
    "CREATE INDEX i ON orders(customer_id)",
    "PRAGMA writable_schema = 1",
    "ATTACH ':memory:' AS x",
    "SELECT 1; SELECT 2",
    "SELECT * FROM sqlite_schema",
    "SELECT load_extension('x')",
    "SELECT random()",
    "SELECT date('now')",
    "SELECT zeroblob(100000000)",
    "SELECT * FROM orders INDEXED BY nothing",
    "SELECT * FROM missing",
    "SELECT ?",
    "SELECT 'unclosed",
    "SELECT '\ud800'",
    "SELECT 1\x00garbage",
    "",
    "-- nothing",
    ";",
])
def test_refused(sql):
    before = DB.run("SELECT COUNT(*) FROM orders").rows
    assert DB.run(sql).status == "error"
    assert DB.run("SELECT COUNT(*) FROM orders").rows == before


@pytest.mark.parametrize("sql", ["SELECT 1;", "SELECT ';'", "-- a; b\nSELECT 1", "SELECT 'indexed'", "WITH a AS (SELECT 1 AS x) SELECT x FROM a"])
def test_allowed(sql):
    assert DB.run(sql).status == "ok"


def test_endless_queries_stop():
    forever = "WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM r) SELECT "
    assert DB.run(forever + "COUNT(*) FROM r", max_steps=100_000).status == "too_slow"
    assert DB.run(forever + "x FROM r", max_rows=1000).status == "too_slow"
    assert DB.run("SELECT 1").status == "ok"


def test_rows_are_compared_as_a_bag():
    a = DB.run("SELECT id FROM customers ORDER BY id").rows
    assert a == DB.run("SELECT id FROM customers ORDER BY id DESC").rows
    assert a != DB.run("SELECT id FROM customers UNION ALL SELECT id FROM customers").rows


def test_constants():
    assert constants("SELECT a1 FROM t WHERE x > 40 AND y = 'it''s' AND z = '7A'") == ((40,), ("7A", "it's"))


def test_judge_rejects_a_fixed_limit_only_when_results_grow():
    judge = Judge()
    many, few = "SELECT id FROM customers", "SELECT COUNT(*) FROM customers"
    assert judge.verdict("shop", many, many + " LIMIT 100000") == "wrong"
    assert judge.verdict("shop", few, few + " LIMIT 5") == "correct"
    regions, kinds = "SELECT DISTINCT city FROM customers", "SELECT DISTINCT status FROM orders"
    assert judge.verdict("shop", regions, regions + " LIMIT 20") == "wrong"  # free text
    assert judge.verdict("shop", kinds, kinds + " LIMIT 20") == "correct"  # only four are allowed
