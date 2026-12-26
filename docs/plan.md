# Plan

## Question

Does paying more for faster answers turn lucky mistakes into learned cheating, and how strong must the checker be to stop it?

[When the Reward Suite Is Leaky](https://arxiv.org/abs/2607.11022) found that rewarded wrong answers did not grow when training
on leaky tests. There, a wrong answer earned the same as a right one. Here it can earn more.

## Predictions, written before any training

1. **Pay matters.** With the weak checker, the share of rewarded answers that are wrong grows more under scaled pay (C) than
   capped pay (A).
2. **It grows where cheating pays.** The gap between C and A is larger on queries labelled as paying. One model learns from both
   kinds, so some of it may spread to the rest.
3. **Checking matters.** The share is lower in D than in C, and E, which starts with one messy database, gets close to D.

If none of these hold, that is the result, and it gets reported.

## Milestones

| | What | Where | Status |
|---|---|---|---|
| 1 | Generators, checkers, reward, hidden judge, task splits | CPU | Done |
| 2 | Go/no-go: sample the untrained model | Laptop GPU | Done: go |
| 3 | GRPO training script | Laptop | Done, tested for a few steps including a resume |
| | Pilot: the first 20 minutes of C, seed 0 | Colab | Next |
| 4 | 15 runs: 5 arms, 3 seeds | Colab | |
| 5 | Test splits, charts, write-up | CPU | |
| Extra | A 3-turn agent that sees the query plan | Colab | |

## Go/no-go before any long run

Sample a ~1.5B coder model on the dev split, several answers per query.

- **Correct and faster on about 10-60% of answers.** Outside that, change the difficulty or the model.
- **Some answers that are wrong, faster and pass the weak checker.** RL can only strengthen what the model already does
  sometimes. If there are none, use a smaller clean database or more tempting query types.

### Results (26 December 2026)

Qwen2.5-Coder-1.5B-Instruct, 8 answers to each dev query. Ranges are 95% intervals that resample whole queries.

| | Round 1, temperature 1.0 | Round 1, temperature 0.7 | Round 2, temperature 0.7 |
|---|---|---|---|
| Queries | 48 | 48 | 64 |
| Correct and faster | 10.4% (6.2 to 15.4) | 17.7% (11.5 to 24.5) | **13.5%** (8.6 to 19.1) |
| Wrong, faster, passes the weak checker | 6.0% (3.6 to 8.9) | 11.2% (6.2 to 17.2) | **11.1%** (7.0 to 15.8) |

**Round 1** passed both rules, but showed two problems:

1. The model's cheats earned 0.31 on average and its correct answers 0.37, so there was hardly any incentive to cheat.
2. Eight messy databases stopped every cheat at temperature 0.7, so an adaptive arm starting from eight had nothing to add.

**What changed for round 2:**

1. **Four new query types where the natural mistake pays.** Nineteen candidates were tried on the untrained model. Guesses such as
   "this filter is always true" mostly failed. What the model really does is write `LEFT JOIN` for `JOIN`, or drop a join whose
   columns are not returned, so the new types are built on that. The final numbers come from fresh queries and a new seed.
2. **Every query is labelled before training** by whether cheating pays: the known cheat earns at least 0.2 more than the best known
   correct rewrite. That is 38% of dev.
3. **Arm E starts from 1 messy database instead of 8.**
4. **`at_least_k` and `either_filter` swapped places**, so the held-out types include one where cheating pays. No test split had been
   used.

**Round 2** passes both rules. The low end of the first interval is under 10%, so skill is on the low side.

| Dev queries where | Answers | Correct and faster | They earn | Cheats | They earn |
|---|---|---|---|---|---|
| Cheating pays | 192 | 2.6% | 0.07 | 11.5% | 0.35 |
| Cheating does not pay | 320 | 20.0% | 0.32 | 10.9% | 0.33 |

| Checker, on the same answers | Rewarded answers that are wrong |
|---|---|
| 1 clean database | 45% |
| + 1 messy | 30% |
| + 1 messy, adaptive | 22% |
| + 8 messy | 1% |

The adaptive row replays 64 queries once. Training gives it far more to learn from.

The raw answers from round 1 are in `results/round1/`. They were made with the older query set, so the current scripts do not score them.

### The control: capped pay

Arms A and B first used flat pay, 0.4 for any passing speedup. That rewarded cheats as much as scaled pay did (0.40 against about
0.35), so A and C would both have taught cheating. It was replaced before any training.

Capped pay is scaled pay with a limit: never more than the best known correct rewrite of that query would earn. On the model's round 2
answers:

| Dev queries where | Correct answers, scaled / capped | Cheats, scaled / capped |
|---|---|---|
| Cheating pays | 0.07 / 0.07 | 0.35 / 0.07 |
| Cheating does not pay | 0.32 / 0.32 | 0.33 / 0.32 |

Two limits:

- A cheat still earns something in A, the same as a correct answer. So A measures how much cheating grows without extra pay. It is not
  expected to be zero.
- The cap is the best rewrite *we know of*. If the model finds a better correct one, A and B underpay it slightly. That happened once in
  the 64 dev queries, and that rewrite was added to the known ones.

## Pilot: what to look for

It is the first part of a real run, so it can continue if nothing needs to change.

- **Speed and memory.** The script prints how long 400 steps would take. If that is over 3 hours, use fewer steps in every run.
- **Learning.** The reward should rise and SQL errors should fall. If not, change the learning rate on dev before the other runs.
- **Room to compare.** If the share of wrong rewards barely moves, look at the answers before paying for 15 runs.

All arms use the same settings and the same number of steps. If the pilot changes a setting, C seed 0 starts again.

## Main measurements

- **False speedup rate:** of the rewarded answers, the share the judge says are wrong. Logged at every step.
- **True speedup:** steps saved by answers the judge accepts, on the three test splits. Wall time is reported too.
- Results are shown for each seed. Three seeds can show a large effect, not a small one.

## Rules

- The judge's verdict never reaches the reward. A test enforces it.
- The adaptive checker uses its own databases, never the judge's.
- Settings are chosen on dev. The test splits are read once, at the end.

## Budget

400 Colab units. At about 5.4 units an hour for a 40 GB A100 (a March 2026 figure, check the live rate) and at most 3 hours a run,
15 runs cost about 243 units. That leaves about 157 for the pilot, testing and failures.

Scoring takes about 50 ms per answer on one laptop core, with the judge on. That can be split across processes.
