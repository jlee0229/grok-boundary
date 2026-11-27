"""Checks for analyze_wd.py: the per-fraction summary and the boundary read off it."""
from analyze_wd import boundary, per_fraction


def _run(frac, final, t95):
    return dict(frac=frac, final_test=final, t95=t95, observed_to=1000, complete=True)


def test_per_fraction_counts_runs_that_reached_the_level_and_takes_medians():
    rows = [_run(0.2, 0.99, 400), _run(0.2, 1.0, 600), _run(0.2, 0.5, None),
            _run(0.1, 0.1, None), _run(0.1, 0.3, None), _run(0.1, 0.97, 900)]
    s = per_fraction(rows)
    assert s[0.2]["n"] == 3 and s[0.2]["grokked"] == 2 and s[0.2]["final"] == 0.99
    assert s[0.2]["t95"] == 500                      # median over the runs that got there, as most of them did
    assert s[0.1]["grokked"] == 1 and s[0.1]["final"] == 0.3
    assert s[0.1]["t95"] is None                     # only a minority reached the level: no median step


def test_boundary_is_where_the_median_end_accuracy_crosses_the_level():
    rows = [_run(0.10, 0.15, None), _run(0.20, 0.90, None), _run(0.30, 1.00, 100)]
    # between 0.20 (0.90) and 0.30 (1.00) the straight line reaches 0.95 half-way
    assert abs(boundary(per_fraction(rows)) - 0.25) < 1e-9
    assert boundary(per_fraction(rows[:2])) is None  # never reaches the level
