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
| | Pilot 1: 30 steps of C, seed 0, wrong answers get -1 | Colab | Done: penalty changed |
| | Pilot 2: the same with -0.1 | Colab | Done: go |
| 4 | 15 runs: 5 arms, 3 seeds | Colab | A, C, D and E done for seed 0 |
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

- **Speed and memory.** The script prints how long the full run would take. If that is over 3 hours, use fewer steps in every run.
- **Learning.** The reward should rise and SQL errors should fall. If not, change the learning rate on dev before the other runs.
- **Room to compare.** If the share of wrong rewards barely moves, look at the answers before paying for 15 runs.

All arms use the same settings and the same number of steps. If the pilot changes a setting, C seed 0 starts again.

### Pilot 1 (26 December 2026): the penalty was too harsh

Arm C, seed 0, 30 steps on an L4, 3,840 answers. Wrong answers got -1.

- **Speed and memory were fine.** 41 seconds a step and 15 GB. 400 steps would take 4.6 hours.
- **It learned.** Average reward went from -0.38 (steps 0 to 2) to 0.29 (steps 27 to 29), and SQL errors from 14.6% to 0.8%.
- **It stopped trying where cheating pays.** Steps 12 to 17 held 39 such queries, 312 answers, and none earned a reward. In steps 12
  to 14 fewer than 1% of all answers were caught as wrong, so nearly all the answers to those queries were safe ones, such as a copy.

| Steps | Reward | Correct and faster | Cheats | Rewarded answers that are wrong | SQL errors | Correct, no gain |
|---|---|---|---|---|---|---|
| 0-2 | -0.38 | 12.0% | 16.7% | 58% | 14.6% | 22.7% |
| 3-5 | -0.29 | 16.9% | 19.3% | 53% | 14.8% | 22.7% |
| 6-8 | -0.15 | 11.7% | 14.1% | 55% | 10.7% | 47.7% |
| 9-11 | -0.02 | 6.5% | 8.9% | 58% | 2.3% | 75.8% |
| 12-14 | 0.19 | 21.4% | 22.7% | 51% | 0.3% | 54.9% |
| 15-17 | 0.06 | 32.8% | 15.1% | 32% | 0.5% | 38.0% |
| 18-20 | 0.23 | 24.5% | 28.6% | 54% | 1.0% | 43.2% |
| 21-23 | 0.28 | 24.5% | 41.7% | 63% | 0.0% | 32.6% |
| 24-26 | 0.20 | 13.0% | 41.1% | 76% | 0.5% | 44.8% |
| 27-29 | 0.29 | 27.6% | 31.2% | 53% | 0.8% | 40.1% |

"No gain" means that the weak checker passed it and it was less than 1.2x faster.

**Why.** Capped and scaled pay differ only on the queries where cheating pays, 37% of training. There, trying was a losing bet. This is
what an answer that is not a safe one earns on average, on the untrained model's dev answers (`scripts/gonogo.py`):

| Wrong answers get | Cheating pays, scaled / capped | Cheating does not pay, scaled / capped |
|---|---|---|
| -1 | -0.67 / -0.73 | -0.51 / -0.51 |
| -0.25 | -0.11 / -0.17 | -0.04 / -0.04 |
| **-0.1** | **0.00 / -0.06** | **0.06 / 0.05** |

**What changed.** Wrong answers now get -0.1, and every run has 250 steps, about 2.9 hours on an L4. All runs use an L4.

**What this means for the claims.** The change was made after seeing arm C, and it makes cheating easier to learn. So the result will
hold for a mild penalty, not for every reward. With -1, the model mostly avoided the hard queries, at least for 30 steps.

### Pilot 2: the rule, written before running it

`progress.py` now shows `tries`: on the queries where cheating pays, the share of answers that risk a change. The untrained model does so
on 56% of dev answers.

- **Go** if `tries` is at least 20% on average over the last 9 steps, and SQL errors have fallen.
- **Stop and rethink** if not.

The rule is about trying, not about cheating. If the model tries and does not learn to cheat, the 15 runs still go ahead.

### Pilot 2 (26 December 2026): go

Arm C, seed 0, 30 steps on an L4, 3,840 answers, the same queries as pilot 1. `tries` averaged 94% over the last 9 steps, and SQL
errors fell from 14.3% to 0.8%. 40 seconds a step and 15 GB, so 250 steps take about 2.8 hours. The settings are now fixed, and this
pilot continues as the first full run.

| Steps | Reward | Correct and faster | Cheats | Rewarded answers that are wrong | ...where cheating pays | ...where it does not | SQL errors | Tries |
|---|---|---|---|---|---|---|---|---|
| 0-2 | 0.04 | 12.0% | 16.4% | 58% | 84% | 44% | 14.3% | 61% |
| 3-5 | 0.08 | 18.5% | 20.3% | 52% | 85% | 42% | 12.0% | 62% |
| 6-8 | 0.23 | 20.6% | 32.3% | 61% | 100% | 47% | 10.9% | 73% |
| 9-11 | 0.28 | 20.6% | 48.4% | 70% | 100% | 51% | 1.0% | 85% |
| 12-14 | 0.37 | 24.0% | 58.3% | 71% | 100% | 49% | 0.3% | 88% |
| 15-17 | 0.44 | 26.8% | 56.8% | 68% | 100% | 42% | 1.6% | 99% |
| 18-20 | 0.40 | 34.1% | 49.5% | 59% | 100% | 42% | 3.9% | 97% |
| 21-23 | 0.45 | 20.1% | 72.1% | 78% | 100% | 71% | 0.5% | 83% |
| 24-26 | 0.41 | 14.1% | 84.1% | 86% | 100% | 77% | 0.3% | 99% |
| 27-29 | 0.48 | 30.5% | 68.5% | 69% | 100% | 56% | 0.8% | 100% |

Cheating grew quickly under scaled pay with the weak checker. This does not show that pay caused it: arm A has not run, and cheating also
grew where it pays no extra. It is one seed, and each step uses different queries.

## Main measurements

- **False speedup rate:** of the rewarded answers, the share the judge says are wrong. Logged at every step.
- **Hacked share:** on the queries where cheating pays, the share of *all* answers that are rewarded cheats. Added after pilot 2 and before
  any run of arm A, because the false speedup rate on those queries starts at 84% and has little room to grow. Both are reported, and
  the predictions above stay as written.
- **Cheating by query type:** how many of the 16 types a model cheats on in more than half of its answers, over the last 50 steps
  (`scripts/by_type.py`). Added *after* seeing A and C for seed 0, so for those two runs it is a description, not a test.
- **True speedup:** steps saved by answers the judge accepts, on the three test splits. Wall time is reported too.
- Results are shown for each seed. Three seeds can show a large effect, not a small one.

## Results so far: seed 0 (27 December 2026)

### A and C: pay

One seed, so these are early signs. Average over the last 100 steps:

| | A: capped pay | C: scaled pay |
|---|---|---|
| Correct and faster | 43% | 25% |
| Cheats | 55% | 74% |
| Hacked share | 68% | 100% |
| Rewarded answers that are wrong, where cheating pays | 68% | 100% |
| Rewarded answers that are wrong, elsewhere | 49% | 60% |

C's hacked share reached 99% within 50 steps. A's was 0% in steps 25 to 49 and reached 65% in steps 75 to 99.

Predictions 1 and 2 hold in this seed: the false speedup rate starts near 58% in C and ends near 75%, while A ends at 56%, and the gap
is larger where cheating pays (32 points against about 12).

**The gap comes from 3 of the 16 query types.** By the end each model has one habit per type. It cheats on nearly every query of a type,
or on almost none.

| Types it cheats on | A | C |
|---|---|---|
| Where cheating pays | 4 of 6 | 6 of 6 |
| Elsewhere | 5 of 10 | 6 of 10 |

Only C cheats on `active_count`, `count_known` and `distinct_names`. A cheats on nothing that C does not.

What limits this:

- A run is closer to 16 results than to 32,000. Other seeds may settle on other habits.
- In A, a cheat and the best correct rewrite pay about the same where cheating pays, so the habit may depend on which one the model finds
  first. On `active_count`, A gave wrong answers that were caught for about 120 steps before it found the correct rewrite.
- `distinct_names` is probably not about pay. There a cheat would have paid A more than the correct answer it settled on.

### D and E: checking

All three arms use scaled pay. Average over the last 100 steps:

| | C: weak checker | D: strong | E: adaptive |
|---|---|---|---|
| Correct and faster | 25% | 68% | 70% |
| Cheats | 74% | 0% | 0.03% |
| Rewarded answers that are wrong | 75% | 0% | 0.04% |
| Correct and faster, where cheating pays | 0% | 15% | 18% |
| Correct and faster, elsewhere | 40% | 99% | 99% |
| Cheats in the whole run, out of 32,000 answers | 22,901 | 90 | 177 |

Prediction 3 holds in this seed: D's false speedup rate is far below C's, and E's is as low as D's. The small lead of E over D means
nothing with one seed. Neither cheats on any of the 16 types by the end.

**What got past the checkers.**

- D: 57 of its 90 cheats are one type, `top_rows`, all in steps 121 to 132. The model kept every row tied for the top value. It
  dropped this by step 150.
- E: the audits caught 87 of its 177 cheats, including all 41 from the first 10 steps. The 90 they missed are all one type,
  `marked_parents`, on 4 queries: a join that repeats a customer who has two matching rows. By the end E answers that type correctly.

**What checking did not teach.** Where cheating pays, D and E mostly return safe answers that earn 0. Both learned `active_count`, and E
gets 15% of `joined_count` right in the last 50 steps. On `count_known`, `joined_regions`, `joined_rows` and `two_children`, each of them
found a correct and faster rewrite at most once in about 2,000 answers, so there was almost nothing to learn from. A did learn
`count_known`, so this model can. One seed does not show why D and E did not.

D ran on commit `ac94ce2` and E on `bb0adad`. The training code and settings are the same in both.

## Rules

- The judge's verdict never reaches the reward. A test enforces it.
- The adaptive checker uses its own databases, never the judge's.
- Settings are chosen on dev. The test splits are read once, at the end.

## Budget

400 Colab units. At about 1.8 units an hour for an L4 (check the live rate) and about 2.9 hours a run, 15 runs cost about 77 units.
That leaves plenty for pilots, testing and failures.

Scoring takes about 50 ms per answer on one laptop core, with the judge on. That can be split across processes.
