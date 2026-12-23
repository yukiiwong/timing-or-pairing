"""Evaluation of a synthetic world, kept so that several tests can use it."""
from functools import lru_cache

from timing_or_pairing import analysis, synthetic
from timing_or_pairing.roster import add_outcomes, build_roster


@lru_cache(maxsize=None)
def result(**world):
    """(frequencies, matched swaps with the primary rule) of the simultaneous occupancy in a synthetic world."""
    J, windows, rollouts = synthetic.scenes(**world)
    roster = add_outcomes(build_roster(windows, J), windows, J)
    r = analysis.evaluate(roster, windows, J, rollouts)
    return r["frequencies"]["events"], r["swaps"][analysis.PRIMARY]["events"]


def zero_inside(e):
    return e["ci95"][0] < 0 < e["ci95"][1]
