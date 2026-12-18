"""
brute_force.py
==============

A slow but very simple "grid search" solver, used ONLY to double-check the
LP solver on small games.

Idea: try a whole grid of coverage vectors (for example every multiple of
0.02 for every target), let the attacker best-respond to each one, and
remember which coverage gave the defender the highest payoff.

Because it only tries grid points, the brute-force answer can be a little bit
WORSE than the true optimum (the true optimum is usually somewhere between
grid points). It should never be noticeably BETTER. So we expect:

    brute_force_value  <=  lp_value  (+ a tiny tolerance)
    lp_value - brute_force_value  is small (shrinks as the grid gets finer)

The number of grid points grows like (1/step) ** num_targets, so keep this to
games with about 4 targets or fewer.
"""

import itertools
import time

import numpy as np

from .evaluation import attacker_best_response
from .solver import SolverResult


def grid_values(step):
    """All the coverage levels we will try for one target: 0, step, 2*step, ..., 1."""
    num_points = int(round(1.0 / step)) + 1
    return np.linspace(0.0, 1.0, num_points)


def solve_brute_force(game, step=0.02, max_targets=4):
    """
    Grid-search the defender's best coverage vector.

    Parameters
    ----------
    game : SecurityGame
    step : float
        Grid spacing. Smaller = more accurate but much slower.
    max_targets : int
        Safety limit so nobody accidentally runs this on a 20-target game.
    """
    if game.num_targets > max_targets:
        raise ValueError(
            f"Brute force is too slow for {game.num_targets} targets "
            f"(limit is {max_targets}). Use the LP solver instead."
        )

    start_time = time.perf_counter()
    levels = grid_values(step)

    best_value = -np.inf
    best_coverage = None
    best_target = None
    points_checked = 0

    # itertools.product gives every combination of levels, one per target.
    # For 3 targets and step 0.02 that is 51 * 51 * 51 = 132,651 combinations.
    for combo in itertools.product(levels, repeat=game.num_targets):
        coverage = np.array(combo)

        # Skip coverage vectors that use more guards than the defender owns.
        if coverage.sum() > game.num_resources + 1e-9:
            continue

        points_checked += 1

        # The attacker looks at this coverage and picks its favourite target.
        target = attacker_best_response(game, coverage)
        value = game.defender_utility(target, coverage)

        if value > best_value:
            best_value = value
            best_coverage = coverage.copy()
            best_target = target

    result = SolverResult(
        coverage=best_coverage,
        defender_utility=best_value,
        attacker_utility=game.attacker_utility(best_target, best_coverage),
        attacked_target=best_target,
        method=f"brute_force_step{step}",
    )
    result.solve_time_seconds = time.perf_counter() - start_time
    result.num_lps_solved = 0
    result.num_feasible_lps = points_checked  # re-used here as "grid points checked"
    return result
