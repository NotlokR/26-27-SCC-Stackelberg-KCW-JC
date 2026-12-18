"""
demo_two_targets.py
===================

The smallest possible walkthrough of the project. Run it with:

    python experiments/demo_two_targets.py

It builds the two-target game we can solve by hand, solves it three
different ways, and shows that all three agree. Read this file first if you
are new to the code.
"""

import os
import sys

# Let Python find the "stackelberg" package when this script is run directly
# from the experiments/ folder (it lives one folder up).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from stackelberg import (  # noqa: E402  (import after the sys.path line on purpose)
    make_two_target_example,
    solve,
    solve_zero_sum_minimax,
    solve_brute_force,
    evaluate_defender_strategy,
    simulate_expected_utility,
    uniform_coverage,
    optimality_gap,
)


def main():
    game = make_two_target_example()
    game.describe()
    print()

    # 1) The main solver: one LP per target.
    print("Multiple-LP solver (verbose):")
    lp_result = solve(game, verbose=True)
    print(lp_result)
    print()

    # 2) A different LP that only works for zero-sum games.
    minimax_result = solve_zero_sum_minimax(game)
    print("Zero-sum minimax LP:")
    print(minimax_result)
    print()

    # 3) Plain grid search.
    brute_result = solve_brute_force(game, step=0.001)
    print("Brute-force grid search:")
    print(brute_result)
    print()

    # What we worked out on paper in game.py: c = [2/3, 1/3], value = -10/3.
    print("Hand-calculated answer: coverage = [0.6667, 0.3333], defender utility = -3.3333")
    print()

    # How bad is the lazy "split the guard 50/50" strategy?
    lazy = uniform_coverage(game)
    lazy_score = evaluate_defender_strategy(game, lazy)
    lazy_gap = optimality_gap(game, lazy, lp_result)
    print(f"Uniform 50/50 strategy: attacker hits target {lazy_score['attacked_target']}, "
          f"defender gets {lazy_score['defender_utility']:.4f} "
          f"(gap to optimum = {lazy_gap['absolute_gap']:.4f})")
    print()

    # Play the optimal strategy 20,000 times for real and check the average.
    sim = simulate_expected_utility(game, lp_result.coverage, lp_result.attacked_target, num_rounds=20000)
    print(f"Simulated 20,000 rounds: mean defender reward {sim['simulated_mean']:.4f} "
          f"(95% CI {sim['ci95_low']:.4f} to {sim['ci95_high']:.4f}), exact value {sim['exact_value']:.4f}")
    print(f"How often each target was actually guarded: {sim['empirical_coverage']}")


if __name__ == "__main__":
    main()
