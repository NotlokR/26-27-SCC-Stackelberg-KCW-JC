"""
game.py
=======

This file describes WHAT a Stackelberg Security Game is, in code.

Quick refresher on the game (see the "Learning the theory" tab of our
SCC Data & Resources doc):

    * There are N TARGETS (places the attacker could hit).
    * The DEFENDER (the "leader") has M RESOURCES (guards, patrols, ...).
      M is smaller than N, so the defender can never protect everything.
    * The defender commits to a RANDOMIZED strategy first. We describe it with
      a COVERAGE VECTOR c = [c_0, c_1, ..., c_{N-1}], where c_t is the
      probability that target t is protected. Each c_t is between 0 and 1,
      and all of them added together can be at most M.
    * The ATTACKER (the "follower") watches the defender for a long time,
      learns the coverage vector, and then attacks the ONE target that is
      best for the attacker. (This is the "sequential move game" idea from
      the Findings tab: leader commits, follower best-responds.)

Every target has four payoff numbers:

    defender_reward_covered[t]   -> defender gets this if t is attacked AND covered   (good for defender, >= 0)
    defender_penalty_uncovered[t]-> defender gets this if t is attacked AND uncovered (bad for defender, < 0)
    attacker_reward_uncovered[t] -> attacker gets this if t is attacked AND uncovered (good for attacker, > 0)
    attacker_penalty_covered[t]  -> attacker gets this if t is attacked AND covered   (bad for attacker, <= 0)

Because coverage is a probability, the EXPECTED utilities when target t is
attacked are just weighted averages:

    U_defender(t, c) = c_t * defender_reward_covered[t]  + (1 - c_t) * defender_penalty_uncovered[t]
    U_attacker(t, c) = c_t * attacker_penalty_covered[t] + (1 - c_t) * attacker_reward_uncovered[t]

Those two formulas are the heart of the whole project. The LP solver, the
brute-force checker, and (later) the RL environment all use them.
"""

import json

import numpy as np


class SecurityGame:
    """
    Holds every number that defines one Stackelberg Security Game.

    We keep the payoffs as numpy arrays (one entry per target) so that we can
    do math on all targets at once when we want to, but most of the code in
    this project still loops over targets one at a time because that is
    easier to read and debug.
    """

    def __init__(
        self,
        defender_reward_covered,
        defender_penalty_uncovered,
        attacker_reward_uncovered,
        attacker_penalty_covered,
        num_resources,
        name="unnamed_game",
    ):
        # Convert everything to float numpy arrays. Doing this here means the
        # rest of the code can assume the types are always the same, even if
        # someone passes in a plain Python list.
        self.defender_reward_covered = np.array(defender_reward_covered, dtype=float)
        self.defender_penalty_uncovered = np.array(defender_penalty_uncovered, dtype=float)
        self.attacker_reward_uncovered = np.array(attacker_reward_uncovered, dtype=float)
        self.attacker_penalty_covered = np.array(attacker_penalty_covered, dtype=float)

        # The number of resources (guards) the defender owns.
        self.num_resources = int(num_resources)

        # A human-readable label, handy when we save results to a CSV.
        self.name = name

        # The number of targets is just the length of any payoff array.
        self.num_targets = len(self.defender_reward_covered)

        # Run some sanity checks right away so a typo in the payoffs is caught
        # now instead of producing a strange answer much later.
        self._check_inputs()

    # ------------------------------------------------------------------ #
    # Input validation
    # ------------------------------------------------------------------ #
    def _check_inputs(self):
        """Raise a helpful error if the game does not make sense."""

        # 1) Every payoff array must have one value per target.
        lengths = [
            len(self.defender_reward_covered),
            len(self.defender_penalty_uncovered),
            len(self.attacker_reward_uncovered),
            len(self.attacker_penalty_covered),
        ]
        if len(set(lengths)) != 1:
            raise ValueError(f"All payoff lists must be the same length, got lengths {lengths}")

        # 2) A game needs at least two targets, otherwise there is no choice.
        if self.num_targets < 2:
            raise ValueError("A security game needs at least 2 targets.")

        # 3) The defender needs at least one resource, and having as many
        #    resources as targets would make the game trivial (cover all).
        if self.num_resources < 1:
            raise ValueError("The defender needs at least 1 resource.")
        if self.num_resources >= self.num_targets:
            print(
                f"[warning] {self.name}: {self.num_resources} resources for "
                f"{self.num_targets} targets means every target can be fully covered."
            )

        # 4) The standard security-game assumption: being covered is better
        #    for the defender, and worse for the attacker, than being uncovered.
        for t in range(self.num_targets):
            if self.defender_reward_covered[t] < self.defender_penalty_uncovered[t]:
                raise ValueError(f"Target {t}: defender should prefer a covered target.")
            if self.attacker_reward_uncovered[t] < self.attacker_penalty_covered[t]:
                raise ValueError(f"Target {t}: attacker should prefer an uncovered target.")

    # ------------------------------------------------------------------ #
    # Utility functions (the two formulas from the top of the file)
    # ------------------------------------------------------------------ #
    def defender_utility(self, target, coverage):
        """Expected defender payoff if `target` is attacked under `coverage`."""
        c = coverage[target]
        covered_part = c * self.defender_reward_covered[target]
        uncovered_part = (1.0 - c) * self.defender_penalty_uncovered[target]
        return covered_part + uncovered_part

    def attacker_utility(self, target, coverage):
        """Expected attacker payoff if `target` is attacked under `coverage`."""
        c = coverage[target]
        covered_part = c * self.attacker_penalty_covered[target]
        uncovered_part = (1.0 - c) * self.attacker_reward_uncovered[target]
        return covered_part + uncovered_part

    def all_attacker_utilities(self, coverage):
        """Return a list with the attacker's expected payoff for every target."""
        utilities = []
        for t in range(self.num_targets):
            utilities.append(self.attacker_utility(t, coverage))
        return np.array(utilities)

    def all_defender_utilities(self, coverage):
        """Return a list with the defender's expected payoff for every target."""
        utilities = []
        for t in range(self.num_targets):
            utilities.append(self.defender_utility(t, coverage))
        return np.array(utilities)

    def is_zero_sum(self):
        """
        True if whatever the defender gains, the attacker loses exactly
        (Findings tab: "Reward for P2 = - Reward for P1").
        """
        same_when_covered = np.allclose(self.defender_reward_covered, -self.attacker_penalty_covered)
        same_when_uncovered = np.allclose(self.defender_penalty_uncovered, -self.attacker_reward_uncovered)
        return bool(same_when_covered and same_when_uncovered)

    # ------------------------------------------------------------------ #
    # Printing / saving helpers
    # ------------------------------------------------------------------ #
    def describe(self):
        """Print a small table of the game so we can eyeball it."""
        print(f"Game '{self.name}': {self.num_targets} targets, {self.num_resources} resource(s)")
        print(f"  zero-sum: {self.is_zero_sum()}")
        print("  target | D covered | D uncovered | A uncovered | A covered")
        for t in range(self.num_targets):
            print(
                f"  {t:6d} | {self.defender_reward_covered[t]:9.2f} | "
                f"{self.defender_penalty_uncovered[t]:11.2f} | "
                f"{self.attacker_reward_uncovered[t]:11.2f} | "
                f"{self.attacker_penalty_covered[t]:9.2f}"
            )

    def to_dict(self):
        """Turn the game into a plain dictionary (useful for saving to JSON)."""
        return {
            "name": self.name,
            "num_resources": self.num_resources,
            "defender_reward_covered": self.defender_reward_covered.tolist(),
            "defender_penalty_uncovered": self.defender_penalty_uncovered.tolist(),
            "attacker_reward_uncovered": self.attacker_reward_uncovered.tolist(),
            "attacker_penalty_covered": self.attacker_penalty_covered.tolist(),
        }

    def save_json(self, path):
        """Save the game so the RL experiments can load the EXACT same game later."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, data):
        """Rebuild a SecurityGame from the dictionary made by to_dict()."""
        return cls(
            defender_reward_covered=data["defender_reward_covered"],
            defender_penalty_uncovered=data["defender_penalty_uncovered"],
            attacker_reward_uncovered=data["attacker_reward_uncovered"],
            attacker_penalty_covered=data["attacker_penalty_covered"],
            num_resources=data["num_resources"],
            name=data.get("name", "loaded_game"),
        )

    @classmethod
    def load_json(cls, path):
        """Load a game that was saved with save_json()."""
        with open(path, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)


# ====================================================================== #
# Ready-made games
# ====================================================================== #
def make_two_target_example():
    """
    A tiny zero-sum game we can solve BY HAND, so we can check the solver.

    Target 0 is worth 10, target 1 is worth 5. One guard.
    If the attacker hits an uncovered target it gains the value and the
    defender loses it. If the target is covered, nobody gains anything.

    Hand solution: the defender wants the attacker to be indifferent, so
        (1 - c0) * 10 = (1 - c1) * 5   and   c0 + c1 = 1
        -> (1 - c0) * 10 = c0 * 5  -> 10 = 15 * c0  -> c0 = 2/3, c1 = 1/3
    and the defender's expected payoff is -(1 - 2/3) * 10 = -10/3 = -3.333...
    """
    values = [10.0, 5.0]
    return SecurityGame(
        defender_reward_covered=[0.0, 0.0],
        defender_penalty_uncovered=[-v for v in values],
        attacker_reward_uncovered=values,
        attacker_penalty_covered=[0.0, 0.0],
        num_resources=1,
        name="two_target_hand_example",
    )


def make_random_game(num_targets, num_resources, seed=None, zero_sum=False, payoff_range=(1.0, 10.0)):
    """
    Build a random security game.

    Payoffs are drawn uniformly from `payoff_range` and given the correct
    sign (rewards positive, penalties negative). This is the usual way random
    security games are generated in the research papers we are reading.

    Parameters
    ----------
    num_targets : int
    num_resources : int
    seed : int or None
        Using a seed means we get the SAME game every time, which is very
        important later: the RL agents must be tested on the exact game we
        solved with the LP.
    zero_sum : bool
        If True, the attacker's payoffs are the exact negatives of the
        defender's payoffs.
    payoff_range : (low, high)
    """
    rng = np.random.default_rng(seed)
    low, high = payoff_range

    defender_reward_covered = rng.uniform(low, high, size=num_targets)
    defender_penalty_uncovered = -rng.uniform(low, high, size=num_targets)

    if zero_sum:
        # Attacker gets exactly what the defender loses, and vice versa.
        attacker_reward_uncovered = -defender_penalty_uncovered
        attacker_penalty_covered = -defender_reward_covered
    else:
        attacker_reward_uncovered = rng.uniform(low, high, size=num_targets)
        attacker_penalty_covered = -rng.uniform(low, high, size=num_targets)

    # Round to 2 decimals so the printed tables are easy to read. This does
    # not change anything important about the game.
    defender_reward_covered = np.round(defender_reward_covered, 2)
    defender_penalty_uncovered = np.round(defender_penalty_uncovered, 2)
    attacker_reward_uncovered = np.round(attacker_reward_uncovered, 2)
    attacker_penalty_covered = np.round(attacker_penalty_covered, 2)

    kind = "zs" if zero_sum else "gs"  # zero-sum or general-sum
    name = f"random_{kind}_T{num_targets}_R{num_resources}_seed{seed}"

    return SecurityGame(
        defender_reward_covered,
        defender_penalty_uncovered,
        attacker_reward_uncovered,
        attacker_penalty_covered,
        num_resources,
        name=name,
    )


def make_complexity_ladder(seed=0, zero_sum=False):
    """
    Step 5 of the proposal: "Repeat process across a ladder of increasingly
    complex games."

    Each rung adds targets (and sometimes resources). Feel free to edit this
    list; everything downstream just loops over whatever is returned.
    """
    # (num_targets, num_resources) for each rung of the ladder
    rungs = [
        (2, 1),
        (3, 1),
        (4, 1),
        (5, 2),
        (8, 2),
        (10, 3),
        (15, 4),
        (20, 5),
    ]

    games = []
    for rung_index, (n_targets, n_resources) in enumerate(rungs):
        # Give every rung its own seed so the games are different from each
        # other but still reproducible.
        game_seed = seed * 1000 + rung_index
        game = make_random_game(n_targets, n_resources, seed=game_seed, zero_sum=zero_sum)
        games.append(game)
    return games
