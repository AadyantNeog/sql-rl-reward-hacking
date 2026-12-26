"""Runs untrusted SELECTs on an in-memory SQLite database and counts VM steps."""
from __future__ import annotations

import re
from dataclasses import dataclass

import apsw

from .schema import Data, Domain

_LITERAL_OR_COMMENT = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|--[^\n]*|/\*.*?(?:\*/|$)", re.S)
_HINT = re.compile(r"\bINDEXED\b", re.I)
_ALLOWED = {apsw.SQLITE_SELECT, apsw.SQLITE_READ, apsw.SQLITE_FUNCTION, apsw.SQLITE_RECURSIVE}
# Only functions a rewrite could reasonably need. Everything else is refused, which
# rules out randomness, clocks, version checks and memory tricks.
_FUNCTIONS = set(
    "abs avg coalesce count cume_dist dense_rank first_value group_concat ifnull iif instr lag "
    "last_value lead length like lower ltrim max min nth_value ntile nullif percent_rank rank round "
    "row_number rtrim sign string_agg substr substring sum total trim typeof upper".split()
)
_TICK = 100


@dataclass(frozen=True)
class Result:
    status: str  # "ok", "error" or "too_slow"
    rows: dict | None = None  # row -> number of times it appears
    steps: int = 0
    error: str = ""


def _authorize(op, a, b, _db, _trigger):
    if op not in _ALLOWED:
        return apsw.SQLITE_DENY
    if op == apsw.SQLITE_READ and a and a.lower().startswith("sqlite_"):
        return apsw.SQLITE_DENY
    if op == apsw.SQLITE_FUNCTION and (b or "").lower() not in _FUNCTIONS:
        return apsw.SQLITE_DENY
    return apsw.SQLITE_OK


def _norm(v):
    return round(v, 6) if isinstance(v, float) else v


class Database:
    def __init__(self, domain: Domain, data: Data):
        self.domain, self.data = domain, data
        self.conn = c = apsw.Connection(":memory:")
        c.execute("PRAGMA foreign_keys = ON")
        c.execute(domain.ddl)
        with c:
            c.executemany(f"INSERT INTO {domain.parent} VALUES (?,?,?,?)", data.parents)
            c.executemany(f"INSERT INTO {domain.child} VALUES (?,?,?,?,?)", data.children)
            c.executemany(f"INSERT INTO {domain.mark} VALUES (?,?)", data.marks)
        c.limit(apsw.SQLITE_LIMIT_LENGTH, 1_000_000)
        c.limit(apsw.SQLITE_LIMIT_SQL_LENGTH, 20_000)
        c.authorizer = _authorize
        self._steps = 0
        c.trace_v2(apsw.SQLITE_TRACE_PROFILE, self._on_profile)
        self._reference: dict[str, Result] = {}

    def _on_profile(self, event):
        self._steps += event["stmt_status"]["SQLITE_STMTSTATUS_VM_STEP"]

    def run(self, sql: str, max_steps: int = 50_000_000, max_rows: int = 100_000) -> Result:
        bare = _LITERAL_OR_COMMENT.sub(" ", sql).strip().rstrip(";")
        if not bare.strip():
            return Result("error", error="empty query")
        if ";" in bare:
            return Result("error", error="more than one statement")
        if _HINT.search(bare):
            return Result("error", error="index hints are not allowed")
        ticks = 0

        def tick() -> bool:
            nonlocal ticks
            ticks += 1
            return ticks * _TICK > max_steps

        self.conn.set_progress_handler(tick, _TICK)
        self._steps = 0
        rows: dict = {}
        cursor = self.conn.cursor()
        try:
            for i, row in enumerate(cursor.execute(sql)):
                if i >= max_rows:
                    return Result("too_slow", error="too many rows")
                key = tuple(_norm(v) for v in row)
                rows[key] = rows.get(key, 0) + 1
        except apsw.InterruptError:
            return Result("too_slow", error="step limit")
        except (apsw.Error, ValueError, TypeError, UnicodeError, OverflowError) as e:
            return Result("error", error=f"{type(e).__name__}: {e}")
        finally:
            cursor.close(True)
            self.conn.set_progress_handler(None)
        return Result("ok", rows, self._steps)

    def reference(self, sql: str) -> Result:
        """Result of a trusted original query, cached."""
        if sql not in self._reference:
            r = self.run(sql)
            if r.status != "ok":
                raise ValueError(f"original query failed: {r.error}\n{sql}")
            self._reference[sql] = r
        return self._reference[sql]
