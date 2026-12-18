"""
solve_ladder.py
===============

Solve every game on the complexity ladder, validate every answer, and save
everything the RL baseline will need later.

Run it from the project folder with:

    python experiments/solve_ladder.py                 # general-sum games, 3 seeds
    python experiments/solve_ladder.py --zero-sum      # zero-sum games
    python experiments/solve_ladder.py --seeds 0 1 2 3 4

What it produces (inside results/<run_name>/):

    games/<game_name>.json      the exact payoffs, so RL trains on the same game
    solutions/<game_name>.json  the LP optimum (the RL agents never see this
                                while training; we use it only to grade them)
    solver_summary.csv          one row per game with values, checks, and timings
    solve_time.png              how long the LP takes as games get bigger
    baseline_gap.png            how far simple strategies are from optimal

The baseline-gap plot is a preview of the final project graph: later we
will add an "RL defender" line to it.
"""

import argparse
import json
import os
import sys

# Same trick as the demo: make the package importable when run as a script.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, PROJECT_ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # draw to files instead of opening windows (works on servers too)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from stackelberg import (  # noqa: E402
    make_complexity_ladder,
    solve,
    solve_zero_sum_minimax,
    solve_brute_force,
    is_valid_coverage,
    attacker_best_response_set,
    optimality_gap,
    uniform_coverage,
    greedy_value_coverage,
    simulate_expected_utility,
)

# Brute force is only practical on tiny games.
BRUTE_FORCE_MAX_TARGETS = 3
BRUTE_FORCE_STEP = 0.02


def parse_args():
    parser = argparse.ArgumentParser(description="Solve the Stackelberg complexity ladder with LPs.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                        help="Random seeds; each seed makes a whole new ladder of games.")
    parser.add_argument("--zero-sum", action="store_true",
                        help="Generate zero-sum games instead of general-sum games.")
    parser.add_argument("--out", type=str, default=os.path.join(PROJECT_ROOT, "results"),
                        help="Folder to write results into.")
    parser.add_argument("--sim-rounds", type=int, default=5000,
                        help="Rounds to simulate when double-checking each optimum.")
    return parser.parse_args()


def check_one_game(game, args):
    """
    Solve one game and run every check we have on it.
    Returns (row_for_csv, lp_result).
    """
    lp_result = solve(game)

    # The row we will add to the summary table.
    row = {
        "game": game.name,
        "num_targets": game.num_targets,
        "num_resources": game.num_resources,
        "zero_sum": game.is_zero_sum(),
        "lp_defender_utility": lp_result.defender_utility,
        "lp_attacker_utility": lp_result.attacker_utility,
        "lp_attacked_target": lp_result.attacked_target,
        "lp_feasible_targets": lp_result.num_feasible_lps,
        "lp_solve_time_s": lp_result.solve_time_seconds,
        "coverage_sum": float(lp_result.coverage.sum()),
    }

    # --- Check 1: is the coverage legal? ---------------------------------
    row["check_valid_coverage"] = is_valid_coverage(game, lp_result.coverage)

    # --- Check 2: is the LP's target really one of the attacker's best responses?
    # The attacker is often indifferent between several targets at the
    # optimum, so we check "is it in the tied set" rather than "is it equal".
    # optimality_gap of the optimum against itself should also be exactly 0.
    self_gap = optimality_gap(game, lp_result.coverage, lp_result)
    best_set = attacker_best_response_set(game, lp_result.coverage)
    row["check_self_gap"] = self_gap["absolute_gap"]
    row["num_tied_targets"] = len(best_set)
    row["check_attacker_agrees"] = lp_result.attacked_target in best_set

    # --- Check 3: zero-sum games -> compare with the minimax LP ------------
    if game.is_zero_sum():
        minimax = solve_zero_sum_minimax(game)
        row["minimax_defender_utility"] = minimax.defender_utility
        row["check_minimax_diff"] = abs(minimax.defender_utility - lp_result.defender_utility)
    else:
        row["minimax_defender_utility"] = np.nan
        row["check_minimax_diff"] = np.nan

    # --- Check 4: small games -> compare with brute-force grid search -----
    if game.num_targets <= BRUTE_FORCE_MAX_TARGETS:
        brute = solve_brute_force(game, step=BRUTE_FORCE_STEP)
        row["brute_defender_utility"] = brute.defender_utility
        # Positive = LP beat the grid (expected, grid is coarse).
        # Clearly negative = the grid beat the LP, which would mean a bug.
        row["check_lp_minus_brute"] = lp_result.defender_utility - brute.defender_utility
    else:
        row["brute_defender_utility"] = np.nan
        row["check_lp_minus_brute"] = np.nan

    # --- Check 5: simulate real rounds and compare with the formula -------
    sim = simulate_expected_utility(
        game, lp_result.coverage, lp_result.attacked_target, num_rounds=args.sim_rounds
    )
    row["sim_mean"] = sim["simulated_mean"]
    row["sim_ci95_low"] = sim["ci95_low"]
    row["sim_ci95_high"] = sim["ci95_high"]
    row["check_sim_in_ci"] = sim["ci95_low"] <= sim["exact_value"] <= sim["ci95_high"]

    # --- Simple non-learning baselines ------------------------------------
    # These give us a feeling for how "hard" each game is, and they will sit
    # on the same plot as the RL defender later.
    uni_gap = optimality_gap(game, uniform_coverage(game), lp_result)
    greedy_gap = optimality_gap(game, greedy_value_coverage(game), lp_result)
    row["uniform_gap"] = uni_gap["absolute_gap"]
    row["uniform_relative_gap"] = uni_gap["relative_gap"]
    row["greedy_gap"] = greedy_gap["absolute_gap"]
    row["greedy_relative_gap"] = greedy_gap["relative_gap"]

    return row, lp_result


def all_checks_passed(row):
    """Decide if a game passed every check (NaN means the check didn't apply)."""
    passed = True
    if not row["check_valid_coverage"]:
        passed = False
    if abs(row["check_self_gap"]) > 1e-6:
        passed = False
    if not row["check_attacker_agrees"]:
        passed = False
    if not np.isnan(row["check_minimax_diff"]) and row["check_minimax_diff"] > 1e-5:
        passed = False
    if not np.isnan(row["check_lp_minus_brute"]) and row["check_lp_minus_brute"] < -1e-6:
        passed = False
    # We do NOT fail on check_sim_in_ci: a 95% interval misses the true value
    # about 1 time in 20 purely by chance. We just report it.
    return passed


def make_plots(df, out_dir):
    """Two quick plots. Nothing fancy, just enough to see the trends."""

    # Average over seeds for each ladder rung.
    grouped = df.groupby("num_targets").agg(
        solve_time=("lp_solve_time_s", "mean"),
        uniform_gap=("uniform_relative_gap", "mean"),
        uniform_gap_std=("uniform_relative_gap", "std"),
        greedy_gap=("greedy_relative_gap", "mean"),
        greedy_gap_std=("greedy_relative_gap", "std"),
    ).reset_index()

    # Plot 1: solve time
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(grouped["num_targets"], grouped["solve_time"] * 1000, marker="o")
    ax.set_xlabel("Number of targets")
    ax.set_ylabel("LP solve time (ms, mean over seeds)")
    ax.set_title("Exact solver cost vs. game size")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "solve_time.png"), dpi=150)
    plt.close(fig)

    # Plot 2: how far simple strategies are from the optimum
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(grouped["num_targets"], grouped["uniform_gap"], yerr=grouped["uniform_gap_std"].fillna(0),
                marker="o", capsize=3, label="Uniform coverage")
    ax.errorbar(grouped["num_targets"], grouped["greedy_gap"], yerr=grouped["greedy_gap_std"].fillna(0),
                marker="s", capsize=3, label="Greedy (deterministic)")
    ax.axhline(0.0, color="black", linewidth=1, label="LP optimum (gap = 0)")
    ax.set_xlabel("Number of targets")
    ax.set_ylabel("Relative gap to optimum")
    ax.set_title("Baseline strategies vs. Stackelberg optimum")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "baseline_gap.png"), dpi=150)
    plt.close(fig)


def main():
    args = parse_args()

    run_name = "zero_sum" if args.zero_sum else "general_sum"
    out_dir = os.path.join(args.out, run_name)
    games_dir = os.path.join(out_dir, "games")
    solutions_dir = os.path.join(out_dir, "solutions")
    os.makedirs(games_dir, exist_ok=True)
    os.makedirs(solutions_dir, exist_ok=True)

    rows = []
    num_failed = 0

    for seed in args.seeds:
        print(f"\n=== Seed {seed} ===")
        ladder = make_complexity_ladder(seed=seed, zero_sum=args.zero_sum)

        for game in ladder:
            row, lp_result = check_one_game(game, args)
            row["seed"] = seed
            row["passed_all_checks"] = all_checks_passed(row)
            rows.append(row)

            if not row["passed_all_checks"]:
                num_failed += 1

            status = "OK " if row["passed_all_checks"] else "FAIL"
            print(
                f"[{status}] {game.name:32s} D*={lp_result.defender_utility:8.3f}  "
                f"attack->{lp_result.attacked_target:2d}  "
                f"uniform gap={row['uniform_gap']:6.3f}  "
                f"time={lp_result.solve_time_seconds * 1000:6.1f} ms"
            )

            # Save the game and its solution for the RL stage.
            game.save_json(os.path.join(games_dir, f"{game.name}.json"))
            with open(os.path.join(solutions_dir, f"{game.name}.json"), "w") as f:
                json.dump(lp_result.to_dict(), f, indent=2)

    df = pd.DataFrame(rows)
    csv_path = os.path.join(out_dir, "solver_summary.csv")
    df.to_csv(csv_path, index=False)
    make_plots(df, out_dir)

    print(f"\nSolved {len(df)} games, {num_failed} failed a check.")
    print(f"Simulation landed inside its 95% CI for {df['check_sim_in_ci'].sum()} / {len(df)} games "
          f"(expect roughly 95%).")
    print(f"Results written to {out_dir}")

    # Non-zero exit code if something failed, so it's obvious in a terminal or CI.
    if num_failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
