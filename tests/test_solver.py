"""
test_solver.py
==============

Automatic checks for the solver. Run them with:

    python -m pytest

If any of these fail after you change the code, the solver is giving wrong
answers and the RL comparison would be meaningless, so fix that first.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from stackelberg import (  # noqa: E402
    SecurityGame,
    make_two_target_example,
    make_random_game,
    solve,
    solve_zero_sum_minimax,
    solve_brute_force,
    is_valid_coverage,
    attacker_best_response_set,
    optimality_gap,
    uniform_coverage,
    greedy_value_coverage,
    sample_guard_placement,
)


def test_two_target_matches_hand_solution():
    """The example we solved on paper: c = [2/3, 1/3], value = -10/3."""
    game = make_two_target_example()
    result = solve(game)
    assert result.coverage == pytest.approx([2 / 3, 1 / 3], abs=1e-6)
    assert result.defender_utility == pytest.approx(-10 / 3, abs=1e-6)


def test_zero_sum_games_match_minimax():
    """In zero-sum games, two completely different LPs must give the same value."""
    for seed in range(10):
        game = make_random_game(num_targets=6, num_resources=2, seed=seed, zero_sum=True)
        lp_value = solve(game).defender_utility
        minimax_value = solve_zero_sum_minimax(game).defender_utility
        assert lp_value == pytest.approx(minimax_value, abs=1e-6)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_lp_beats_or_matches_brute_force(seed):
    """The grid search can never beat the exact LP (it can only be slightly worse)."""
    game = make_random_game(num_targets=3, num_resources=1, seed=seed)
    lp_value = solve(game).defender_utility
    brute_value = solve_brute_force(game, step=0.02).defender_utility
    assert lp_value >= brute_value - 1e-6
    # ...and with a 0.02 grid it should be close.
    assert lp_value - brute_value < 0.5


def test_solution_is_valid_and_self_consistent():
    """Coverage must be legal and the attacker must really pick the LP's target."""
    for seed in range(10):
        for zero_sum in (False, True):
            game = make_random_game(num_targets=8, num_resources=3, seed=seed, zero_sum=zero_sum)
            result = solve(game)
            assert is_valid_coverage(game, result.coverage)
            assert result.attacked_target in attacker_best_response_set(game, result.coverage)
            assert optimality_gap(game, result.coverage, result)["absolute_gap"] == pytest.approx(0.0, abs=1e-6)


def test_no_simple_strategy_beats_the_optimum():
    """Uniform and greedy coverage should never have a negative gap."""
    for seed in range(10):
        game = make_random_game(num_targets=10, num_resources=3, seed=seed)
        result = solve(game)
        for strategy in (uniform_coverage(game), greedy_value_coverage(game)):
            assert optimality_gap(game, strategy, result)["absolute_gap"] >= -1e-6


def test_guard_sampling_matches_coverage():
    """Over many rounds, each target should be guarded about c_t of the time."""
    rng = np.random.default_rng(123)
    coverage = np.array([0.7, 0.5, 0.3, 0.5])  # sums to 2
    counts = np.zeros(4)
    rounds = 20000
    for _ in range(rounds):
        guarded = sample_guard_placement(coverage, num_resources=2, rng=rng)
        assert guarded.sum() <= 2  # never more guards than we own
        counts += guarded
    assert counts / rounds == pytest.approx(coverage, abs=0.02)


def test_bad_game_is_rejected():
    """Payoffs where the defender prefers being UNcovered should raise an error."""
    with pytest.raises(ValueError):
        SecurityGame(
            defender_reward_covered=[-5, 1],
            defender_penalty_uncovered=[5, -1],
            attacker_reward_uncovered=[1, 1],
            attacker_penalty_covered=[-1, -1],
            num_resources=1,
        )


def test_save_and_load_round_trip(tmp_path):
    """A saved game must load back exactly, so RL trains on the same game we solved."""
    game = make_random_game(num_targets=5, num_resources=2, seed=7)
    path = tmp_path / "game.json"
    game.save_json(path)
    loaded = SecurityGame.load_json(path)
    assert solve(loaded).defender_utility == pytest.approx(solve(game).defender_utility)
