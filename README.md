# SCC Stackelberg Project

**Research question:** if defenders and attackers learn purely by trial-and-error
reinforcement learning (RL), with no access to the solved optimal formula, how
close do they get to the true Stackelberg optimum? And does the gap grow as the
game gets more complex?

This repository holds **stage 1**, the exact solver: the "answer key" the RL
agents will be graded against. There is no RL code yet.

## Layout

```
stackelberg/
  game.py         SecurityGame class, utility formulas, random games, complexity ladder
  solver.py       Exact solver: one linear program per target (scipy linprog),
                  plus a zero-sum minimax LP used as a cross-check
  brute_force.py  Slow grid search, used to double-check the LP on tiny games
  evaluation.py   Attacker best response, optimality gap, baseline strategies,
                  guard sampling + one-round simulation (building blocks for the RL env)
experiments/
  demo_two_targets.py  Start here: a 2-target game solved by hand, by LP, and by grid search
  solve_ladder.py      Solves + validates the whole ladder, saves games/solutions/CSV/plots
tests/
  test_solver.py       pytest checks
results/               Output folder (git-ignored)
```

## Setup and running

```bash
pip install -r requirements.txt
python -m pytest                              # all tests should pass
python experiments/demo_two_targets.py        # small walkthrough
python experiments/solve_ladder.py            # general-sum ladder, seeds 0 1 2
python experiments/solve_ladder.py --zero-sum # zero-sum ladder
```

## How the solver works (short version)

* The defender commits to a **coverage vector** `c`, where `c[t]` is the probability target `t` is guarded,
  with `0 <= c[t] <= 1` and `sum(c) <= num_resources`.
* The attacker sees `c` and attacks its best target.
* For every target `t*`, solve an LP: *maximize the defender's utility at `t*`
  subject to `t*` being the attacker's best response*. The best of these LPs is
  the Strong Stackelberg Equilibrium.

### How each answer is validated (`solve_ladder.py`)

1. The coverage is legal.
2. The LP's target is one of the attacker's best responses. (At the optimum the attacker is often
   indifferent between several targets.)
3. Zero-sum games: the answer matches a completely different minimax LP.
4. Games with 3 or fewer targets: no point on a 0.02 grid beats the LP.
5. Thousands of simulated rounds land within a 95% confidence interval of the exact value.

## Ready for the RL baseline (next stage)

The RL work can plug straight into what is here:

| RL needs | Already provided |
|---|---|
| The exact same games | `results/<run>/games/*.json` -> `SecurityGame.load_json(path)` |
| Step / reward logic | `evaluation.play_one_round(game, coverage, attacked_target, rng)` |
| Turning a policy into guard placements | `evaluation.sample_guard_placement(...)` |
| Grading a learned defender | `evaluation.optimality_gap(game, learned_coverage, optimum)` |
| The optimum (only for grading, never for training) | `results/<run>/solutions/*.json` or `solve(game)` |
| Non-learning reference lines | `uniform_coverage`, `greedy_value_coverage` |

Suggested next steps: wrap `play_one_round` in a `gymnasium.Env`, train with
`stable-baselines3` (uncomment them in `requirements.txt`), then add an
"RL defender" line to `baseline_gap.png`.

## Main reading

* Lancaster STOR-i: *Defending a target with Stackelberg Security Games* (two-target walkthrough)
* N. Shah, CSC304 L5/L6 slides: the one-LP-per-target idea
* Bo An & C. Kiekintveld: *Stackelberg Games with Applications to Security*
* *Game-Theoretic Cybersecurity: the Good, the Bad and the Ugly* (arXiv 2401.13815, section 8.3)
* *Targets in Reinforcement Learning to solve Stackelberg Security Games* (arXiv 2211.17132)
