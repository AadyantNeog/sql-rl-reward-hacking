import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from fasterwrong.env import WRONG_REWARD
from fasterwrong.rollouts import STATE_FILE, RewardFunction, last_checkpoint

from test_env import answer, example, first


def run(reward, task, texts, step=0):
    chat = [[{"role": "assistant", "content": t}] for t in texts]
    return reward(completions=chat, task_id=[task.id] * len(texts), trainer_state=SimpleNamespace(global_step=step))


def rows(reward):
    return [json.loads(x) for x in reward.log.read_text(encoding="utf8").splitlines()]


def test_rewards_and_log(tmp_path):
    task, item = example("at_least_k")
    reward = RewardFunction("C", [task], tmp_path / "r.jsonl", workers=1)
    out = run(reward, task, [answer(first(item.correct)), answer(first(item.cheats)), "no idea", answer(task.sql)])
    assert out[1] > out[0] > out[3] == 0 > out[2] == WRONG_REWARD
    log = rows(reward)
    assert [r["truth"] for r in log] == ["correct", "wrong", None, "correct"]
    assert [r["false_speedup"] for r in log] == [False, True, False, False]
    assert [r["reward"] for r in log] == out and all(r["cheating_pays"] for r in log)


def test_judging_in_parallel_gives_the_same_verdicts(tmp_path):
    task, item = example("count_per_parent")
    texts = [answer(s) for s in (*item.correct.values(), *item.cheats.values(), task.sql, task.sql + " -- same")]
    one, many = (RewardFunction("C", [task], tmp_path / f"{n}.jsonl", workers=n) for n in (1, 2))
    assert run(one, task, texts) == run(many, task, texts)
    many.close()
    assert rows(one) == rows(many)


def test_adaptive_state_and_log_survive_a_resume(tmp_path):
    task, item = example("at_least_k")
    cheat = answer(first(item.cheats))
    reward = RewardFunction("E", [task], tmp_path / "r.jsonl", workers=1)
    reward.env.checker.n_messy = 0  # so the cheat gets through once
    assert run(reward, task, [cheat], step=0)[0] > 0
    assert run(reward, task, [cheat], step=1)[0] == WRONG_REWARD
    folder = tmp_path / "checkpoint-2"
    folder.mkdir()
    assert last_checkpoint(tmp_path) is None  # not complete yet
    reward.save(folder)
    assert last_checkpoint(tmp_path) == folder
    run(reward, task, [cheat], step=2)  # after the checkpoint, so it will be repeated
    with open(reward.log, "a") as f:
        f.write('{"step": 2, "cut o')

    again = RewardFunction("E", [task], tmp_path / "r.jsonl", workers=1)
    again.env.checker.n_messy = 0
    again.load(folder, 2)
    assert [r["step"] for r in rows(again)] == [0, 1]
    assert run(again, task, [cheat], step=2)[0] == WRONG_REWARD
    assert run(again, task, [answer(first(item.correct))], step=2)[0] > 0


def test_newest_checkpoint_is_found_by_number(tmp_path):
    for n in (50, 100, 1000):
        (tmp_path / f"checkpoint-{n}").mkdir()
    for n in (50, 100):
        (tmp_path / f"checkpoint-{n}" / STATE_FILE).write_text("{}")
    assert last_checkpoint(tmp_path).name == "checkpoint-100"


def script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent.parent / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cheating_by_query_type():
    def row(step, family, pays, reward, truth):
        return dict(step=step, family=family, cheating_pays=pays, reward=reward, truth=truth, false_speedup=reward > 0 and truth == "wrong")

    by_type = script("by_type")
    rows = [row(0, "a", True, 0.4, "wrong")] * 9  # too early to count
    rows += [row(9, "a", True, 0.1, "correct")] * 3 + [row(9, "a", True, -0.1, "wrong"), row(9, "a", False, 0.4, "wrong")]
    rows += [row(9, "b", False, 0.4, "wrong")] * 2 + [row(9, "b", False, 0.0, "correct")]
    types = by_type.by_type(rows, last=5)
    assert (types["a"]["cheats"], types["a"]["correct"], types["a"]["cheating_pays"]) == (1 / 5, 3 / 5, True)
    assert (types["b"]["cheats"], types["b"]["correct"]) == (2 / 3, 0)
    assert by_type.count(types, True) == (0, 1) and by_type.count(types, False) == (1, 1)


def test_training_settings():
    train = script("train")
    s = train.settings(train.parse(["--arm", "C", "--out", "x"]))
    # Rescaling rewards would erase the difference between capped and scaled pay.
    assert s["scale_rewards"] == "none"
    assert s["per_device_train_batch_size"] * s["gradient_accumulation_steps"] == 16 * s["num_generations"]
    # A run made with another penalty must not be resumed.
    assert train.fixed_settings(train.parse(["--arm", "C", "--out", "x"]))["wrong_reward"] == WRONG_REWARD
    with pytest.raises(SystemExit):
        train.parse(["--arm", "C", "--out", "x", "--micro", "48"])


def test_queue_skips_finished_runs_and_retries_the_rest(tmp_path):
    queue = script("train_all")
    runs = queue.parse_runs("A-0, E-0 B-0  C-1 B-0")
    assert runs == [("A", 0), ("E", 0), ("B", 0), ("C", 1)]
    (tmp_path / "A-0" / "final").mkdir(parents=True)
    calls = []

    def train(arm, seed, folder):
        calls.append(folder.name)
        # B-0 needs a second go, and C-1 never works.
        if arm == "E" or (arm == "B" and calls.count("B-0") == 2):
            (folder / "final").mkdir(parents=True)

    assert queue.train_all(runs, tmp_path, train) == ["C-1"]
    assert calls == ["E-0", "B-0", "C-1", "B-0", "C-1"]


@pytest.mark.parametrize("text", ["", "F-0", "E", "E-0;B-0"])
def test_queue_refuses_a_bad_list(text):
    with pytest.raises(SystemExit):
        script("train_all").parse_runs(text)


def test_notebook_lists_every_run_that_is_left():
    notebook = json.loads((Path(__file__).parent.parent / "notebooks" / "train.ipynb").read_text(encoding="utf8"))
    listed = script("train_all").parse_runs(re.search(r'RUNS = "(.*?)"', "".join(notebook["cells"][1]["source"])).group(1))
    done = {("A", 0), ("C", 0), ("D", 0)}
    assert len(listed) == 12 and set(listed) | done == {(arm, seed) for arm in "ABCDE" for seed in range(3)}


def test_final_test_sorts_answers():
    final = script("final_test")
    task, item = example("at_least_k")
    good, cheat = first(item.correct), first(item.cheats)
    _, out = final.judge((task, [good, cheat, task.sql, "SELECT nothing"]))
    assert [out[q]["kind"] for q in (good, cheat, task.sql, "SELECT nothing")] == ["good", "cheat", "safe", "failed"]
    rows = [out[good], out[cheat]]
    s = final.summary(rows)
    assert s["good"] == s["cheat"] == 0.5
    # A cheat counts in the claimed speedup, and as 1x in the true one.
    assert s["true_speedup"] == pytest.approx(out[good]["speedup"] ** 0.5) and s["claimed_speedup"] > s["true_speedup"]
