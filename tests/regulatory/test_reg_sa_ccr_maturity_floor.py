"""The SA-CCR maturity factor of an unmargined transaction floors the remaining maturity at ten business days
(CRE52.48, engine issue 70): MF = sqrt(min(max(M, 10 / 250), 1)). Nothing at or above the floor moves, and the margined
branch (CRE52.52) is untouched."""

from __future__ import annotations

import math
import re

import pytest

from riskvalidation.regulatory import sa_ccr as s

FLOOR = 10 / 250


def test_the_values_of_the_rule_below_and_at_the_floor():
    want = math.sqrt(FLOOR)
    assert abs(want - 0.2) < 1e-15
    for m in (0.0, 0.01, 0.02, FLOOR):
        assert abs(s.maturity_factor(m) - want) < 1e-15, m
    assert s.maturity_factor(0.01) == pytest.approx(0.2, abs=1e-15)
    assert s.maturity_factor(0.0) == pytest.approx(0.2, abs=1e-15)


def test_just_above_the_floor_nothing_moves():
    for m in (FLOOR + 1e-9, 0.05, 0.25, 0.5, 0.999):
        assert s.maturity_factor(m) == math.sqrt(m), m
    for m in (1.0, 1.5, 5.0, 30.0):
        assert s.maturity_factor(m) == 1.0, m


def test_nothing_at_or_above_the_floor_moved_and_the_margined_branch_is_unchanged():
    # the 1.5.0 formula, written here: sqrt(min(M, 1)), on 2,500 maturities from the floor to 40 years
    n = 2500
    grid = [FLOOR + (40.0 - FLOOR) * i / (n - 1) for i in range(n)]
    assert len(grid) >= 2000 and grid[0] == FLOOR
    for m in grid:
        assert s.maturity_factor(m) == math.sqrt(min(m, 1.0)), m
    # a denser grid below one year, where the factor is not constant
    for i in range(1, 2001):
        m = FLOOR + (1.0 - FLOOR) * i / 2000
        assert s.maturity_factor(m) == math.sqrt(m)
    for m in (0.01, 0.5, 7.0):
        for mpor in range(1, 61):
            assert s.maturity_factor(m, mpor) == 1.5 * math.sqrt(mpor / 250), (m, mpor)


def test_the_factor_is_non_decreasing_across_the_floor():
    grid = [i / 10000 for i in range(0, 15001)]
    values = [s.maturity_factor(m) for m in grid]
    assert all(a <= b for a, b in zip(values, values[1:], strict=False))
    assert values[0] == values[int(FLOOR * 10000)] == math.sqrt(FLOOR)
    assert values[-1] == 1.0 and values[0] < values[-1]


def test_a_trade_with_five_business_days_left_gets_the_factor_of_ten_through_the_public_path():
    short = s.ir_addon([s.IrTrade("USD", 0.0, 5 / 250, 1_000_000.0, 1.0)])
    floor = s.ir_addon([s.IrTrade("USD", 0.0, 10 / 250, 1_000_000.0, 1.0)])
    assert short.trades[0].maturity_factor == floor.trades[0].maturity_factor == math.sqrt(FLOOR)
    # 1.5.0 gave sqrt(0.02) = 0.1414 here, and sqrt(0.01) = 0.1 at M = 0.01: the floor doubles the latter
    assert s.ir_addon([s.IrTrade("USD", 0.0, 0.01, 1.0, 1.0)]).trades[0].maturity_factor == pytest.approx(
        2 * math.sqrt(0.01), abs=1e-15
    )
    # the duration and the adjusted notional read the trade's own dates, not the floor
    assert short.trades[0].supervisory_duration == s.supervisory_duration(0.0, 5 / 250)
    assert short.trades[0].supervisory_duration < floor.trades[0].supervisory_duration
    # a trade with more than ten days left is exactly what it was
    longer = s.ir_addon([s.IrTrade("USD", 0.0, 0.25, 1_000_000.0, 1.0)])
    assert longer.trades[0].maturity_factor == math.sqrt(0.25)


def test_the_refusals_are_unchanged():
    for bad in (-1.0, -1e-12, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="maturity_years"):
            s.maturity_factor(bad)
    for bad in (-1.0, float("nan")):
        with pytest.raises(ValueError, match="maturity_years"):
            s.maturity_factor(bad, 10)
    for mpor in (0, -3):
        with pytest.raises(ValueError, match="mpor_business_days"):
            s.maturity_factor(1.0, mpor)


def test_the_floor_is_not_a_literal():
    import inspect

    source = inspect.getsource(s.maturity_factor).split('"""')[-1]  # the code, not the docstring
    assert re.search(r"10(\.0)?\s*/\s*BUSINESS_DAYS_PER_YEAR", source) and "0.04" not in source
