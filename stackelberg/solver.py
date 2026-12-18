"""
solver.py
=========

Step 2 of the proposal: "Compute and validate the optimal defender strategy
using linear programming."

THE MAIN IDEA ("Multiple LPs")
------------------------------
We do not know in advance which target the attacker will end up hitting.
So we simply TRY EVERY TARGET:

    For each target t* (one at a time):
        Pretend the attacker is going to attack t*.
        Find the coverage vector c that is best for the defender, under the
        rule that t* really must be the attacker's favourite target
        (attacking t* is at least as good for the attacker as attacking any
        other target).

    Out of all of those N little problems, keep the one where the defender
    does best. That coverage vector is the optimal (Strong Stackelberg
    Equilibrium) strategy.

Each little problem is a LINEAR PROGRAM because U_defender and U_attacker are
straight-line functions of the coverage (see game.py). This is the "one
linear program per possible attacker target" trick from the CSC304 slides.

Written out, the LP for a single guessed target t* is:

    maximize    c[t*] * Rd_cov[t*] + (1 - c[t*]) * Pd_unc[t*]
    subject to  U_attacker(t', c) <= U_attacker(t*, c)   for every target t'
                sum(c) <= num_resources
                0 <= c[t] <= 1                          for every target t

We use scipy.optimize.linprog to solve it. linprog only MINIMIZES and only
accepts constraints of the form  A_ub @ x <= b_ub, so a little bit of algebra
is needed to rearrange things into that form. Each step is commented below.
"""

import time

import numpy as np
from scipy.optimize import linprog


# A small number used to decide when two floating point numbers are "equal".
TOLERANCE = 1e-7


class SolverResult:
    """
    A simple container for the answer the solver produces.

    We could return a plain dictionary, but a small class makes it easier to
    remember which fields exist, and gives us a nice print() output.
    """

    def __init__(self, coverage, defender_utility, attacker_utility, attacked_target, method):
        self.coverage = np.array(coverage, dtype=float)
        self.defender_utility = float(defender_utility)
        self.attacker_utility = float(attacker_utility)
        self.attacked_target = int(attacked_target)
        self.method = method

        # These get filled in by the solver functions after the fact.
        self.solve_time_seconds = 0.0
        self.num_lps_solved = 0
        self.num_feasible_lps = 0
        # Defender value for every guessed target (None if that LP was infeasible).
        self.value_per_target = []

    def __repr__(self):
        coverage_text = ", ".join(f"{c:.4f}" for c in self.coverage)
        return (
            f"SolverResult(method={self.method}, attacked_target={self.attacked_target}, "
            f"defender_utility={self.defender_utility:.4f}, "
            f"attacker_utility={self.attacker_utility:.4f}, coverage=[{coverage_text}])"
        )

    def to_dict(self):
        """Flatten the result into a dictionary (for pandas / CSV files)."""
        return {
            "method": self.method,
            "attacked_target": self.attacked_target,
            "defender_utility": self.defender_utility,
            "attacker_utility": self.attacker_utility,
            "coverage": self.coverage.tolist(),
            "solve_time_seconds": self.solve_time_seconds,
            "num_lps_solved": self.num_lps_solved,
            "num_feasible_lps": self.num_feasible_lps,
        }


# ---------------------------------------------------------------------- #
# Building ONE linear program
# ---------------------------------------------------------------------- #
def build_lp_for_target(game, target_star):
    """
    Build the matrices for the LP that assumes the attacker hits `target_star`.

    Returns (objective, A_ub, b_ub, bounds, constant) where
        linprog minimizes  objective @ c
        and the real defender utility is  -(objective @ c) + constant
    """
    n = game.num_targets

    # ---------------- Objective ---------------- #
    # Defender utility at t*:
    #   c[t*] * Rd_cov + (1 - c[t*]) * Pd_unc
    # = c[t*] * (Rd_cov - Pd_unc) + Pd_unc
    #
    # The "+ Pd_unc" part is a constant that does not depend on c, so the LP
    # can ignore it; we add it back at the end.
    # linprog minimizes, so we flip the sign to turn "maximize" into "minimize".
    slope = game.defender_reward_covered[target_star] - game.defender_penalty_uncovered[target_star]
    constant = game.defender_penalty_uncovered[target_star]

    objective = np.zeros(n)
    objective[target_star] = -slope

    # ---------------- Constraints ---------------- #
    # We will collect rows of A_ub and entries of b_ub in plain Python lists
    # and convert them to numpy at the end. (Simpler than pre-allocating.)
    A_rows = []
    b_values = []

    # Attacker utility at any target t, written as a line in c[t]:
    #   U_a(t) = c[t] * Pa_cov[t] + (1 - c[t]) * Ra_unc[t]
    #          = c[t] * (Pa_cov[t] - Ra_unc[t]) + Ra_unc[t]
    #          = c[t] * a_slope[t] + Ra_unc[t]
    a_slope = game.attacker_penalty_covered - game.attacker_reward_uncovered

    # (1) Best-response constraints: U_a(t') - U_a(t*) <= 0 for every t' != t*
    #     c[t'] * a_slope[t'] + Ra_unc[t'] - c[t*] * a_slope[t*] - Ra_unc[t*] <= 0
    #  -> c[t'] * a_slope[t'] - c[t*] * a_slope[t*] <= Ra_unc[t*] - Ra_unc[t']
    for t_other in range(n):
        if t_other == target_star:
            continue  # comparing t* with itself is always 0 <= 0, skip it
        row = np.zeros(n)
        row[t_other] = a_slope[t_other]
        row[target_star] = -a_slope[target_star]
        rhs = game.attacker_reward_uncovered[target_star] - game.attacker_reward_uncovered[t_other]
        A_rows.append(row)
        b_values.append(rhs)

    # (2) Resource constraint: c[0] + c[1] + ... + c[n-1] <= num_resources
    A_rows.append(np.ones(n))
    b_values.append(float(game.num_resources))

    A_ub = np.array(A_rows)
    b_ub = np.array(b_values)

    # (3) Each coverage probability is between 0 and 1.
    bounds = [(0.0, 1.0) for _ in range(n)]

    return objective, A_ub, b_ub, bounds, constant


def solve_lp_for_target(game, target_star):
    """
    Solve the single LP for `target_star`.

    Returns (coverage, defender_value) or (None, None) if this target can
    never be made the attacker's best response (the LP is infeasible).
    """
    objective, A_ub, b_ub, bounds, constant = build_lp_for_target(game, target_star)

    # "highs" is the modern, reliable LP algorithm built into scipy.
    result = linprog(c=objective, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")

    if not result.success:
        # Status 2 means "infeasible": there is no coverage vector that would
        # make t* the attacker's favourite. That is normal and expected for
        # low-value targets, so it is not an error.
        return None, None

    coverage = result.x

    # Clean up tiny numerical noise like -1e-12 or 1.0000000001.
    coverage = np.clip(coverage, 0.0, 1.0)

    # Convert the LP objective back into the real defender utility.
    defender_value = -result.fun + constant

    # Double check by recomputing the utility directly from the game. These
    # two numbers should agree; if they don't, something is wrong with the
    # algebra in build_lp_for_target.
    check_value = game.defender_utility(target_star, coverage)
    if abs(check_value - defender_value) > 1e-5:
        print(f"[warning] LP value {defender_value:.6f} != recomputed value {check_value:.6f}")

    return coverage, defender_value


# ---------------------------------------------------------------------- #
# The full solver: try every target, keep the best
# ---------------------------------------------------------------------- #
def solve_stackelberg_multiple_lps(game, verbose=False):
    """
    Compute the Strong Stackelberg Equilibrium of a security game.

    Returns a SolverResult describing the optimal defender coverage.
    """
    start_time = time.perf_counter()

    best_value = -np.inf
    best_coverage = None
    best_target = None

    value_per_target = []
    num_feasible = 0

    for target_star in range(game.num_targets):
        coverage, value = solve_lp_for_target(game, target_star)
        value_per_target.append(value)

        if coverage is None:
            if verbose:
                print(f"  target {target_star}: infeasible (can't be the attacker's best response)")
            continue

        num_feasible += 1
        if verbose:
            print(f"  target {target_star}: defender value {value:.4f}")

        # Keep the best LP found so far. Using "> best + TOLERANCE" means that
        # if two LPs tie, we keep the first one, which keeps runs repeatable.
        if value > best_value + TOLERANCE:
            best_value = value
            best_coverage = coverage
            best_target = target_star

    # At least one LP must be feasible: the target with the highest attacker
    # utility under ANY coverage is always a valid best response.
    if best_coverage is None:
        raise RuntimeError("No LP was feasible. This should never happen; check the game payoffs.")

    attacker_value = game.attacker_utility(best_target, best_coverage)

    result = SolverResult(
        coverage=best_coverage,
        defender_utility=best_value,
        attacker_utility=attacker_value,
        attacked_target=best_target,
        method="multiple_lps",
    )
    result.solve_time_seconds = time.perf_counter() - start_time
    result.num_lps_solved = game.num_targets
    result.num_feasible_lps = num_feasible
    result.value_per_target = value_per_target
    return result


# ---------------------------------------------------------------------- #
# A second, independent LP for ZERO-SUM games (used as a cross-check)
# ---------------------------------------------------------------------- #
def solve_zero_sum_minimax(game):
    """
    For zero-sum games the Stackelberg answer equals the classic MINIMAX
    answer: the defender maximizes its WORST-CASE payoff over all targets.

        maximize    v
        subject to  v <= U_defender(t, c)   for every target t
                    sum(c) <= num_resources
                    0 <= c[t] <= 1

    This is a completely different LP from the multiple-LP method, so if both
    methods agree on zero-sum games we can be confident the solver is correct.

    Variables are x = [c_0, ..., c_{n-1}, v].
    """
    if not game.is_zero_sum():
        print(f"[warning] {game.name} is not zero-sum; the minimax answer may differ from Stackelberg.")

    start_time = time.perf_counter()
    n = game.num_targets

    # Maximize v  ->  minimize -v
    objective = np.zeros(n + 1)
    objective[n] = -1.0

    A_rows = []
    b_values = []

    # v - U_d(t, c) <= 0
    # U_d(t, c) = c[t] * (Rd_cov - Pd_unc) + Pd_unc
    # -> v - c[t] * (Rd_cov - Pd_unc) <= Pd_unc
    for t in range(n):
        row = np.zeros(n + 1)
        row[t] = -(game.defender_reward_covered[t] - game.defender_penalty_uncovered[t])
        row[n] = 1.0
        A_rows.append(row)
        b_values.append(game.defender_penalty_uncovered[t])

    # Resource constraint (v gets a 0 coefficient here)
    resource_row = np.zeros(n + 1)
    resource_row[:n] = 1.0
    A_rows.append(resource_row)
    b_values.append(float(game.num_resources))

    # Coverage in [0, 1]; v can be any real number.
    bounds = [(0.0, 1.0) for _ in range(n)] + [(None, None)]

    result = linprog(
        c=objective,
        A_ub=np.array(A_rows),
        b_ub=np.array(b_values),
        bounds=bounds,
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"Minimax LP failed: {result.message}")

    coverage = np.clip(result.x[:n], 0.0, 1.0)
    value = result.x[n]

    # In a zero-sum game the attacker picks the target that is WORST for the
    # defender, so find that target.
    defender_utils = game.all_defender_utilities(coverage)
    attacked_target = int(np.argmin(defender_utils))

    solver_result = SolverResult(
        coverage=coverage,
        defender_utility=value,
        attacker_utility=game.attacker_utility(attacked_target, coverage),
        attacked_target=attacked_target,
        method="zero_sum_minimax",
    )
    solver_result.solve_time_seconds = time.perf_counter() - start_time
    solver_result.num_lps_solved = 1
    solver_result.num_feasible_lps = 1
    return solver_result


def solve(game, verbose=False):
    """
    The one function other parts of the project should call.

    It is just a thin wrapper today, but having a single entry point means
    that if we ever switch solvers, the RL code will not need to change.
    """
    return solve_stackelberg_multiple_lps(game, verbose=verbose)
