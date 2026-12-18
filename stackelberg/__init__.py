"""
stackelberg
===========

Our SCC project package: Stackelberg Security Games, an exact
linear-programming solver, and the evaluation tools the reinforcement
learning (RL) baseline will be measured with.

Typical use:

    from stackelberg import make_random_game, solve, optimality_gap

    game = make_random_game(num_targets=5, num_resources=2, seed=1)
    optimum = solve(game)
    print(optimum)
"""

from .game import (
    SecurityGame,
    make_two_target_example,
    make_random_game,
    make_complexity_ladder,
)
from .solver import (
    SolverResult,
    solve,
    solve_stackelberg_multiple_lps,
    solve_zero_sum_minimax,
)
from .evaluation import (
    is_valid_coverage,
    attacker_best_response,
    attacker_best_response_set,
    evaluate_defender_strategy,
    optimality_gap,
    uniform_coverage,
    greedy_value_coverage,
    sample_guard_placement,
    play_one_round,
    simulate_expected_utility,
)
from .brute_force import solve_brute_force

__all__ = [
    "SecurityGame",
    "make_two_target_example",
    "make_random_game",
    "make_complexity_ladder",
    "SolverResult",
    "solve",
    "solve_stackelberg_multiple_lps",
    "solve_zero_sum_minimax",
    "is_valid_coverage",
    "attacker_best_response",
    "attacker_best_response_set",
    "evaluate_defender_strategy",
    "optimality_gap",
    "uniform_coverage",
    "greedy_value_coverage",
    "sample_guard_placement",
    "play_one_round",
    "simulate_expected_utility",
    "solve_brute_force",
]
