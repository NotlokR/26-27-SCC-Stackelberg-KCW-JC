"""
evaluation.py
=============

Tools for JUDGING any defender strategy against the true optimum.

This file is the bridge between the LP solver (which we have now) and the
reinforcement learning baseline (which we will build next). The RL agents
will never see the LP solution while they train, but AFTER training we will:

    1. Take the strategy the RL defender learned (a coverage vector).
    2. Let a perfect attacker best-respond to it.
    3. Compare the defender's payoff with the LP optimum -> the "gap".

That gap is the main dependent variable of the project (proposal step 4:
"Measure variance between agents' learned strategy and the true optimal
outcome").

It also contains the pieces an RL environment needs to simulate ONE round of
play: turning a coverage vector into an actual guard placement, and paying
out rewards.
"""

import numpy as np


# Two attacker utilities closer than this are treated as a tie.
TIE_TOLERANCE = 1e-6


# ---------------------------------------------------------------------- #
# Checking a coverage vector
# ---------------------------------------------------------------------- #
def is_valid_coverage(game, coverage, tolerance=1e-6):
    """True if every c_t is in [0, 1] and the total does not exceed the resources."""
    coverage = np.asarray(coverage, dtype=float)
    if len(coverage) != game.num_targets:
        return False
    if np.any(coverage < -tolerance) or np.any(coverage > 1.0 + tolerance):
        return False
    if coverage.sum() > game.num_resources + tolerance:
        return False
    return True


# ---------------------------------------------------------------------- #
# The attacker's best response
# ---------------------------------------------------------------------- #
def attacker_best_response_set(game, coverage):
    """
    Return EVERY target that is (within TIE_TOLERANCE) a best response.

    At the Stackelberg optimum the attacker is usually indifferent between
    several targets: that is exactly how the defender "squeezes" the attacker.
    In zero-sum games those tied targets also give the defender the same
    payoff, so it does not matter which one we call "the" attacked target.
    """
    attacker_utils = game.all_attacker_utilities(coverage)
    best_attacker_value = np.max(attacker_utils)
    return [t for t in range(game.num_targets) if attacker_utils[t] >= best_attacker_value - TIE_TOLERANCE]


def attacker_best_response(game, coverage, tie_break="defender"):
    """
    Return the target a fully-informed attacker would hit.

    If several targets give the attacker (almost) the same payoff we need a
    rule to choose between them:
        "defender" -> pick the tied target that is best for the defender.
                      This is the STRONG Stackelberg assumption, and it is the
                      assumption our LP solver makes.
        "attacker_worst" -> pick the tied target that is worst for the
                      defender (a pessimistic / "weak" Stackelberg view).
        "first"    -> pick the lowest-numbered tied target.
    """
    # Every target within TIE_TOLERANCE of the best is a candidate.
    tied_targets = attacker_best_response_set(game, coverage)

    if len(tied_targets) == 1 or tie_break == "first":
        return tied_targets[0]

    defender_utils = [game.defender_utility(t, coverage) for t in tied_targets]
    if tie_break == "defender":
        return tied_targets[int(np.argmax(defender_utils))]
    if tie_break == "attacker_worst":
        return tied_targets[int(np.argmin(defender_utils))]

    raise ValueError(f"Unknown tie_break rule: {tie_break}")


def evaluate_defender_strategy(game, coverage, tie_break="defender"):
    """
    Score a coverage vector the way the project will score RL agents:
    a perfect attacker responds, and we report what everyone gets.
    """
    coverage = np.asarray(coverage, dtype=float)
    if not is_valid_coverage(game, coverage):
        raise ValueError(f"Invalid coverage vector for {game.name}: {coverage}")

    target = attacker_best_response(game, coverage, tie_break=tie_break)
    return {
        "attacked_target": target,
        "defender_utility": game.defender_utility(target, coverage),
        "attacker_utility": game.attacker_utility(target, coverage),
    }


# ---------------------------------------------------------------------- #
# The optimality gap (main dependent variable)
# ---------------------------------------------------------------------- #
def optimality_gap(game, coverage, optimal_result, tie_break="defender"):
    """
    How much worse is `coverage` than the LP optimum?

    Returns a dictionary with:
        absolute_gap  = optimal defender utility - this strategy's utility
                        (0 means perfect; bigger is worse)
        relative_gap  = absolute_gap divided by the range of defender payoffs
                        in this game, so games with different payoff sizes
                        can be compared on the same plot
        coverage_l1   = sum of |c_learned - c_optimal|, a "how different do
                        the strategies look" measure
    """
    score = evaluate_defender_strategy(game, coverage, tie_break=tie_break)

    absolute_gap = optimal_result.defender_utility - score["defender_utility"]

    # Normalize by the biggest possible swing in defender payoff.
    payoff_range = game.defender_reward_covered.max() - game.defender_penalty_uncovered.min()
    if payoff_range <= 0:
        payoff_range = 1.0  # protect against dividing by zero in weird games
    relative_gap = absolute_gap / payoff_range

    coverage_l1 = float(np.sum(np.abs(np.asarray(coverage) - optimal_result.coverage)))

    return {
        "absolute_gap": float(absolute_gap),
        "relative_gap": float(relative_gap),
        "coverage_l1": coverage_l1,
        "learned_defender_utility": float(score["defender_utility"]),
        "optimal_defender_utility": float(optimal_result.defender_utility),
        "learned_attacked_target": score["attacked_target"],
        "optimal_attacked_target": optimal_result.attacked_target,
    }


# ---------------------------------------------------------------------- #
# Simple baseline strategies to compare against
# ---------------------------------------------------------------------- #
def uniform_coverage(game):
    """Spread the guards evenly over every target. A natural 'no thinking' baseline."""
    each = game.num_resources / game.num_targets
    return np.full(game.num_targets, min(each, 1.0))


def greedy_value_coverage(game):
    """
    Fully guard the targets the defender would lose the most on, and leave
    the rest empty. This is a deterministic (non-random) strategy, which is
    exactly what the Stackelberg idea says is easy for an attacker to exploit.
    """
    coverage = np.zeros(game.num_targets)
    # Sort targets from biggest defender loss (most negative) to smallest.
    order = np.argsort(game.defender_penalty_uncovered)
    for t in order[: game.num_resources]:
        coverage[t] = 1.0
    return coverage


# ---------------------------------------------------------------------- #
# Simulating actual rounds of play (what an RL environment will need)
# ---------------------------------------------------------------------- #
def sample_guard_placement(coverage, num_resources, rng):
    """
    Turn a coverage vector (probabilities) into a REAL placement of guards
    for one round, so that over many rounds target t is guarded a fraction
    c_t of the time.

    We use "comb sampling":
      * Lay the coverage probabilities end to end on a number line, so
        target 0 owns [0, c_0), target 1 owns [c_0, c_0 + c_1), and so on.
      * Pick one random starting point u in [0, 1).
      * Drop guards at u, u + 1, u + 2, ... (one per resource).
      * A target is guarded if one of those points lands in its piece.
    Since each piece is at most 1 long, no target gets two guards, and the
    chance that a piece of length c_t is hit is exactly c_t.

    Returns a boolean numpy array: True where a guard is placed.
    """
    coverage = np.asarray(coverage, dtype=float)
    guarded = np.zeros(len(coverage), dtype=bool)

    u = rng.random()
    guard_points = [u + k for k in range(num_resources)]

    left_edge = 0.0
    for t in range(len(coverage)):
        right_edge = left_edge + coverage[t]
        for point in guard_points:
            if left_edge <= point < right_edge:
                guarded[t] = True
        left_edge = right_edge

    return guarded


def play_one_round(game, coverage, attacked_target, rng):
    """
    Play ONE round of the game and hand out the actual (not expected) rewards.

    This is what an RL environment's step() function will call: the
    defender's policy produces a coverage vector, the attacker's policy picks
    a target, and this function says what happened.

    Returns (defender_reward, attacker_reward, was_covered, guarded_array)
    """
    guarded = sample_guard_placement(coverage, game.num_resources, rng)
    was_covered = bool(guarded[attacked_target])

    if was_covered:
        defender_reward = game.defender_reward_covered[attacked_target]
        attacker_reward = game.attacker_penalty_covered[attacked_target]
    else:
        defender_reward = game.defender_penalty_uncovered[attacked_target]
        attacker_reward = game.attacker_reward_uncovered[attacked_target]

    return float(defender_reward), float(attacker_reward), was_covered, guarded


def simulate_expected_utility(game, coverage, attacked_target, num_rounds=10000, seed=0):
    """
    Estimate the defender's expected utility by actually playing many rounds.

    This is a sanity check that the sampling above matches the exact formula
    in game.py, and it previews the "statistical reliability" part of the
    proposal: we report a mean AND a 95% confidence interval.
    """
    rng = np.random.default_rng(seed)
    rewards = []
    times_covered = np.zeros(game.num_targets)

    for _ in range(num_rounds):
        d_reward, _a_reward, _covered, guarded = play_one_round(game, coverage, attacked_target, rng)
        rewards.append(d_reward)
        times_covered += guarded

    rewards = np.array(rewards)
    mean = rewards.mean()
    # Standard error of the mean, then a normal-approximation 95% interval.
    std_error = rewards.std(ddof=1) / np.sqrt(num_rounds)
    ci_low = mean - 1.96 * std_error
    ci_high = mean + 1.96 * std_error

    return {
        "simulated_mean": float(mean),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "exact_value": float(game.defender_utility(attacked_target, coverage)),
        "empirical_coverage": times_covered / num_rounds,
    }
