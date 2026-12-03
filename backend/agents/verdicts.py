"""
Paper2Signal — verdict rules, defined once.

The Scorer agent writes one of four actions. "Hidden gem" and "overhyped" are
derived from two numbers the pipeline produces: the production score (Scorer,
0-10) and the predicted hype (Sentinel, 0-10). The API, global chat and the
frontend all use these definitions; before, the Today page used hype ≥ 7 and
score < 5 for "overhyped" while chat used ≤ 5.5, and looked for a "Watch"
action the Scorer never produces.
"""

from typing import Optional

ACTIONS = ("Adopt", "Strong Experiment", "Experiment", "Skip")

GEM_MIN_SCORE       = 7.0   # production-ready enough to matter ...
GEM_MAX_HYPE        = 4.0   # ... but little predicted attention
OVERHYPED_MIN_HYPE  = 7.0   # high predicted attention ...
OVERHYPED_MAX_SCORE = 5.5   # ... with weak production evidence


def is_hidden_gem(score: Optional[float], hype: Optional[float]) -> bool:
    return score is not None and hype is not None and score >= GEM_MIN_SCORE and hype <= GEM_MAX_HYPE


def is_overhyped(score: Optional[float], hype: Optional[float]) -> bool:
    return score is not None and hype is not None and hype >= OVERHYPED_MIN_HYPE and score <= OVERHYPED_MAX_SCORE
