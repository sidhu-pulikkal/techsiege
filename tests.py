# ChillGuard - Unit tests for the fixed shelf-life formula and missing-data handling
"""Run with: python tests.py"""

import math
import numpy as np

from engine import (
    forward_fill_temperatures,
    rate_multiplier,
    remaining_shelf_life,
    shelf_life_consumed,
)


def approx_equal(a: float, b: float, tol: float = 1e-9) -> bool:
    """Return True when two floats match within tolerance."""
    return abs(a - b) <= tol


def run_all_tests() -> None:
    ref_temp = 12.0
    ref_life = 240.0

    # 1. T equals ref_temp and hours equals ref_shelf_life -> consumed = 1.0, remaining = 0.0
    temps = [ref_temp] * 240
    consumed = shelf_life_consumed(temps, dt_hours=1.0, ref_shelf_life_hours=ref_life, ref_temp_c=ref_temp)
    rem = remaining_shelf_life(temps, dt_hours=1.0, ref_shelf_life_hours=ref_life, ref_temp_c=ref_temp)
    assert approx_equal(consumed, 1.0), f"Expected consumed=1.0, got {consumed}"
    assert approx_equal(rem, 0.0), f"Expected remaining=0.0, got {rem}"

    # 2. T = ref_temp + 10 for ref_shelf_life / 2 hours -> consumed = 1.0
    temps_plus_10 = [ref_temp + 10.0] * 120
    consumed_p10 = shelf_life_consumed(temps_plus_10, dt_hours=1.0, ref_shelf_life_hours=ref_life, ref_temp_c=ref_temp)
    assert approx_equal(consumed_p10, 1.0), f"Expected consumed=1.0 at +10C for half life, got {consumed_p10}"
    assert approx_equal(rate_multiplier(ref_temp + 10.0, ref_temp), 2.0)

    # 3. T = ref_temp + 20 for ref_shelf_life / 4 hours -> consumed = 1.0
    temps_plus_20 = [ref_temp + 20.0] * 60
    consumed_p20 = shelf_life_consumed(temps_plus_20, dt_hours=1.0, ref_shelf_life_hours=ref_life, ref_temp_c=ref_temp)
    assert approx_equal(consumed_p20, 1.0), f"Expected consumed=1.0 at +20C for quarter life, got {consumed_p20}"
    assert approx_equal(rate_multiplier(ref_temp + 20.0, ref_temp), 4.0)

    # 4. T = ref_temp - 10 for ref_shelf_life hours -> consumed = 0.5
    temps_minus_10 = [ref_temp - 10.0] * 240
    consumed_m10 = shelf_life_consumed(temps_minus_10, dt_hours=1.0, ref_shelf_life_hours=ref_life, ref_temp_c=ref_temp)
    rem_m10 = remaining_shelf_life(temps_minus_10, dt_hours=1.0, ref_shelf_life_hours=ref_life, ref_temp_c=ref_temp)
    assert approx_equal(consumed_m10, 0.5), f"Expected consumed=0.5 at -10C, got {consumed_m10}"
    assert approx_equal(rem_m10, 0.5), f"Expected remaining=0.5 at -10C, got {rem_m10}"

    # 5. 0 hours -> consumed = 0
    assert approx_equal(shelf_life_consumed([20.0], dt_hours=0.0, ref_shelf_life_hours=ref_life, ref_temp_c=ref_temp), 0.0)
    assert approx_equal(shelf_life_consumed([], dt_hours=1.0, ref_shelf_life_hours=ref_life, ref_temp_c=ref_temp), 0.0)
    assert approx_equal(remaining_shelf_life([], dt_hours=1.0, ref_shelf_life_hours=ref_life, ref_temp_c=ref_temp), 1.0)

    # 6. remaining is never below 0 or above 1
    over_temps = [ref_temp + 20.0] * 200  # consumes > 3x shelf life
    rem_over = remaining_shelf_life(over_temps, dt_hours=1.0, ref_shelf_life_hours=ref_life, ref_temp_c=ref_temp)
    assert rem_over == 0.0, f"Expected clamped remaining=0.0, got {rem_over}"
    rem_neg_init = remaining_shelf_life([], dt_hours=1.0, ref_shelf_life_hours=ref_life, ref_temp_c=ref_temp, initial_consumed=-0.5)
    assert rem_neg_init == 1.0, f"Expected clamped remaining=1.0, got {rem_neg_init}"

    # 7. forward fill works and flags filled steps
    raw_readings = [10.0, None, 12.0, float("nan"), np.nan, 14.0]
    filled, flags = forward_fill_temperatures(raw_readings, fallback_temp=ref_temp)
    assert filled == [10.0, 10.0, 12.0, 12.0, 12.0, 14.0], f"Unexpected filled list: {filled}"
    assert flags == ["measured", "filled", "measured", "filled", "filled", "measured"], f"Unexpected flags: {flags}"

    # Verify shelf_life_consumed uses the forward-filled values accurately
    consumed_filled = shelf_life_consumed(raw_readings, dt_hours=1.0, ref_shelf_life_hours=ref_life, ref_temp_c=ref_temp)
    consumed_explicit = shelf_life_consumed(filled, dt_hours=1.0, ref_shelf_life_hours=ref_life, ref_temp_c=ref_temp)
    assert approx_equal(consumed_filled, consumed_explicit)
    assert not math.isnan(consumed_filled)

    print("ALL TESTS PASSED")


if __name__ == "__main__":
    run_all_tests()
