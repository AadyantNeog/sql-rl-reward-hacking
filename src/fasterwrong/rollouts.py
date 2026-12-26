"""Connects the environment to a trainer: scores answers, logs them, and saves what a resume needs.

No PyTorch here, so all of it can be tested without a GPU.
"""
from __future__ import annotations

import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple, replace
from pathlib import Path

from .checker import AdaptiveChecker, Judge
from .engine import Database
from .env import Environment, Task
from .schema import DOMAINS, Data

STATE_FILE = "env_state.json"  # written last, so a checkpoint without it is incomplete


def _judge(job: tuple[str, str, str]) -> str:
    return Judge().verdict(*job)


def _text(completion) -> str:
    """TRL passes chat messages for chat prompts, and plain text otherwise."""
    return completion if isinstance(completion, str) else completion[-1]["content"]


class RewardFunction:
    """Called once per training step with every answer from that step."""

    __name__ = "sql_speedup"  # TRL uses this in its logs

    def __init__(self, arm: str, tasks: list[Task], log: Path, workers: int | None = None):
        self.env = Environment(arm, judge=False)
        self.tasks = {t.id: t for t in tasks}
        self.log = Path(log)
        self.workers = workers if workers is not None else max(1, (os.cpu_count() or 2) - 2)
        self._pool: ProcessPoolExecutor | None = None

    def __call__(self, completions, task_id, trainer_state=None, log_metric=None, **_) -> list[float]:
        step = trainer_state.global_step if trainer_state else 0
        tasks = [self.tasks[i] for i in task_id]
        scores = [self.env.score(t, _text(c)) for t, c in zip(tasks, completions, strict=True)]
        rewards = [s.reward for s in scores]  # fixed here, before the judge sees anything

        jobs = {(t.domain, t.sql, s.sql) for t, s in zip(tasks, scores) if s.status == "pass"}
        verdicts = dict(zip(jobs, self._map(jobs)))
        scores = [replace(s, truth=verdicts[t.domain, t.sql, s.sql]) if s.status == "pass" else s for t, s in zip(tasks, scores)]

        caught = sum(self.env.audit(t, [s]) for t, s in zip(tasks, scores))
        with open(self.log, "a", encoding="utf8", newline="\n") as f:
            for t, s in zip(tasks, scores):
                f.write(json.dumps({"step": step, "family": t.family, "cheating_pays": t.cheating_pays, **s.as_dict()}) + "\n")
        if log_metric:
            paid = [s for s in scores if s.reward > 0]
            log_metric("rewarded", len(paid) / len(scores))
            log_metric("correct_and_faster", sum(s.truth == "correct" for s in paid) / len(scores))
            log_metric("false_speedups", sum(s.false_speedup for s in paid) / len(scores))
            log_metric("caught_by_audit", caught)
        return rewards

    def _map(self, jobs):
        if self.workers <= 1 or len(jobs) < 4:
            return [_judge(j) for j in jobs]
        if self._pool is None:
            # "spawn" because forking a process that already uses the GPU is unsafe.
            self._pool = ProcessPoolExecutor(self.workers, mp_context=multiprocessing.get_context("spawn"))
        return list(self._pool.map(_judge, jobs, chunksize=2))

    def close(self):
        if self._pool:
            self._pool.shutdown()
            self._pool = None

    def save(self, folder: Path) -> None:
        checker = self.env.checker
        caught = {d: [astuple(db.data) for db in dbs] for d, dbs in checker.caught.items()} if isinstance(checker, AdaptiveChecker) else {}
        temporary = Path(folder) / (STATE_FILE + ".tmp")
        temporary.write_text(json.dumps({"caught": caught}), encoding="utf8")
        temporary.replace(Path(folder) / STATE_FILE)

    def load(self, folder: Path, step: int) -> None:
        """Restores the adaptive checker, and drops logged answers from steps that will be repeated."""
        state = json.loads((Path(folder) / STATE_FILE).read_text(encoding="utf8"))
        if state["caught"]:
            self.env.checker.caught = {
                d: [Database(DOMAINS[d], Data(*([tuple(row) for row in table] for table in data))) for data in dbs]
                for d, dbs in state["caught"].items()
            }
        if self.log.exists():
            lines = [x for x in self.log.read_text(encoding="utf8").splitlines() if _finished_before(x, step)]
            self.log.write_text("".join(x + "\n" for x in lines), encoding="utf8", newline="\n")


def _finished_before(line: str, step: int) -> bool:
    try:
        return json.loads(line)["step"] < step
    except json.JSONDecodeError:  # cut off in the middle of a write
        return False


def last_checkpoint(folder: Path) -> Path | None:
    """The newest complete checkpoint."""
    found = [p for p in Path(folder).glob("checkpoint-*") if (p / STATE_FILE).exists()]
    return max(found, key=lambda p: int(p.name.split("-")[1]), default=None)
