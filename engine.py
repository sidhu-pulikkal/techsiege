# ChillGuard - Shelf-life, spoilage risk, and cold-chain decision engine
"""
Core shelf-life math, Monte Carlo risk prediction, action optimizer, and
200-lot policy evaluation for ChillGuard.

Key terms explained:
- Reference shelf life: total hours a product lasts when held at its reference temperature.
- Rate multiplier (Q10 = 2 rule): every 10 deg C warmer doubles spoilage speed; every 10 deg C cooler halves it.
- Forward fill: replacing a missing sensor reading with the most recent valid reading before it.
- Monte Carlo simulation: running hundreds of random future travel scenarios to estimate spoilage odds.
- Brier score: an accuracy metric for risk predictions (0.0 is perfect, lower is better).
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from data_sources import CITIES, FALLBACK_OUTSIDE_TEMP_C, haversine_km

# ---------------------------------------------------------------------------
# Editable decision and cost constants (owner can adjust these values here)
# ---------------------------------------------------------------------------
MONTE_CARLO_RUNS = 500
RISK_LIMIT = 0.05  # Safety limit: options above 5% spoilage risk are filtered out first

# Transport, energy, handling, service, and discount cost assumptions (in INR)
TRANSPORT_COST_PER_KM_RS = 28.0          # Reefer truck fuel and driver cost per km
REROUTE_DISPATCH_BASE_RS = 900.0         # Fixed route diversion & buyer coordination fee
ENERGY_COST_PER_KWH_RS = 12.0            # Electricity / diesel-gen cost per kWh
COLD_STORAGE_KW_DRAW = 15.0              # Cold-room power draw per hour (kW)
COLD_STORAGE_HOLD_HOURS = 12.0           # Billed storage holding window (hours)
COLD_STORAGE_HANDLING_COST_RS = 1500.0   # Unloading and pallet handling fee
SERVICE_CALL_COST_RS = 3500.0            # Mobile refrigeration technician callout fee
SELL_EARLY_DISCOUNT_LOW = 0.15           # 15% discount for early local market sale (2.0h)
SELL_EARLY_DISCOUNT_HIGH = 0.30          # 30% discount for express clearance sale (1.2h)

# Delay & temperature uncertainty assumptions used in Monte Carlo risk runs
DELAY_FACTOR_STD = 0.15
EXTRA_DELAY_PROB = 0.12
EXTRA_DELAY_MIN_HOURS = 1.0
EXTRA_DELAY_MAX_HOURS = 3.0
COOLER_FAULT_TAU_HOURS = 2.0
COOLER_REPAIR_TAU_HOURS = 1.0
ESTIMATED_HIGHWAY_SPEED_KMH = 50.0

# Default path to products table
PRODUCTS_CSV_PATH = Path(__file__).resolve().parent / "products.csv"


def load_products(csv_path: Path | str = PRODUCTS_CSV_PATH) -> pd.DataFrame:
    """Load product shelf-life parameters from products.csv and clean whitespace."""
    df = pd.read_csv(csv_path)
    df.columns = [col.strip() for col in df.columns]
    for col in ("product", "api_commodity_name"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    return df


def format_inr(amount: float) -> str:
    """Format an amount in Indian Rupees with standard lakh/crore grouping (e.g. Rs 1,24,500)."""
    rounded = int(round(float(amount)))
    sign = "-" if rounded < 0 else ""
    digits = str(abs(rounded))
    if len(digits) <= 3:
        return f"{sign}₹{digits}"
    last_three = digits[-3:]
    rest = digits[:-3]
    groups: list[str] = []
    while len(rest) > 2:
        groups.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.append(rest)
    grouped = ",".join(reversed(groups)) + "," + last_three
    return f"{sign}₹{grouped}"


def _is_missing_temp(value: object) -> bool:
    """Return True if a temperature reading is None, NaN, or not a valid number."""
    if value is None:
        return True
    try:
        return math.isnan(float(value))
    except (TypeError, ValueError):
        return True


def forward_fill_temperatures(
    temps_c: Iterable[float | None],
    fallback_temp: float | None = None,
) -> tuple[list[float], list[str]]:
    """
    Replace missing readings with the last valid reading and flag each step.

    Returns:
        filled_temps: list of numeric temperatures in degrees C.
        step_flags: list where each entry is "measured" or "filled".
    """
    raw_list = list(temps_c)
    filled_temps: list[float] = []
    step_flags: list[str] = []
    last_known: float | None = None

    for value in raw_list:
        if _is_missing_temp(value):
            fill_val = last_known if last_known is not None else fallback_temp
            if fill_val is None:
                for probe in raw_list:
                    if not _is_missing_temp(probe):
                        fill_val = float(probe)
                        break
            if fill_val is None:
                fill_val = 0.0
            filled_temps.append(float(fill_val))
            step_flags.append("filled")
        else:
            numeric_val = float(value)
            last_known = numeric_val
            filled_temps.append(numeric_val)
            step_flags.append("measured")

    return filled_temps, step_flags


def rate_multiplier(T: float, ref_temp_c: float) -> float:
    """
    Compute spoilage speed multiplier at temperature T (deg C) vs ref_temp_c.

    Formula: rate_multiplier = 2 ** ((T - ref_temp_c) / 10)
    """
    return 2.0 ** ((float(T) - float(ref_temp_c)) / 10.0)


def shelf_life_consumed(
    temps_c: Iterable[float | None],
    dt_hours: float | Iterable[float],
    ref_shelf_life_hours: float,
    ref_temp_c: float,
) -> float:
    """
    Compute total fraction of shelf life consumed across time steps of dt_hours.

    dt_hours may be a single float (uniform step length) or a list of per-step hours.
    Missing readings (None or NaN) are forward-filled before applying the fixed formula.
    No randomness is used here.
    """
    if ref_shelf_life_hours <= 0:
        return 0.0

    filled_temps, _ = forward_fill_temperatures(temps_c, fallback_temp=ref_temp_c)
    if not filled_temps:
        return 0.0

    if isinstance(dt_hours, (int, float)):
        if dt_hours <= 0:
            return 0.0
        dt_list = [float(dt_hours)] * len(filled_temps)
    else:
        dt_list = [max(0.0, float(x)) for x in dt_hours]
        if len(dt_list) != len(filled_temps):
            raise ValueError("dt_hours sequence length must match temps_c length")

    consumed_total = 0.0
    for temp, step_dt in zip(filled_temps, dt_list):
        if step_dt > 0:
            consumed_total += (step_dt / float(ref_shelf_life_hours)) * rate_multiplier(temp, ref_temp_c)

    return float(consumed_total)


def remaining_shelf_life(
    temps_c: Iterable[float | None],
    dt_hours: float | Iterable[float],
    ref_shelf_life_hours: float,
    ref_temp_c: float,
    initial_consumed: float = 0.0,
) -> float:
    """
    Compute remaining shelf life fraction, always clamped between 0.0 and 1.0.
    """
    in_transit = shelf_life_consumed(temps_c, dt_hours, ref_shelf_life_hours, ref_temp_c)
    total_consumed = float(initial_consumed) + in_transit
    return max(0.0, min(1.0, 1.0 - total_consumed))


def shelf_life_trace(
    temps_c: Iterable[float | None],
    dt_hours: float | Iterable[float],
    ref_shelf_life_hours: float,
    ref_temp_c: float,
    initial_consumed: float = 0.0,
) -> dict[str, list]:
    """
    Return step-by-step shelf-life calculation details for charts and Formula Check.
    """
    filled_temps, step_flags = forward_fill_temperatures(temps_c, fallback_temp=ref_temp_c)
    rates: list[float] = []
    step_consumed: list[float] = []
    cumulative_consumed: list[float] = []
    remaining_series: list[float] = []

    if isinstance(dt_hours, (int, float)):
        dt_list = [max(0.0, float(dt_hours))] * len(filled_temps)
    else:
        dt_list = [max(0.0, float(x)) for x in dt_hours]

    running = float(initial_consumed)
    for temp, step_dt in zip(filled_temps, dt_list):
        rate = rate_multiplier(temp, ref_temp_c)
        used = (step_dt / float(ref_shelf_life_hours)) * rate if (step_dt > 0 and ref_shelf_life_hours > 0) else 0.0
        running += used
        rates.append(rate)
        step_consumed.append(used)
        cumulative_consumed.append(running)
        remaining_series.append(max(0.0, min(1.0, 1.0 - running)))

    return {
        "filled_temps": filled_temps,
        "flags": step_flags,
        "rates": rates,
        "step_consumed": step_consumed,
        "cumulative_consumed": cumulative_consumed,
        "remaining": remaining_series,
    }


def classify_risk_label(spoilage_risk: float) -> str:
    """Classify risk as Low (<5%), Medium (5%-25%), or High (>25%)."""
    if spoilage_risk < 0.05:
        return "Low"
    if spoilage_risk <= 0.25:
        return "Medium"
    return "High"


def compute_data_confidence(lot: dict[str, Any]) -> tuple[str, float]:
    """
    Compute data confidence from the share of non-missing readings in the last 6 simulated hours.

    High >= 80%, Medium 50%-79%, Low < 50%.
    """
    readings = lot.get("readings", [])
    if len(readings) <= 1:
        return "High", 1.0

    current_elapsed = float(lot.get("elapsed_hours", 0.0))
    window_start = max(0.0, current_elapsed - 6.0)
    window_readings = [
        r for r in readings[1:] if float(r.get("elapsed_hours", 0.0)) >= window_start
    ]
    if not window_readings:
        window_readings = readings[1:]

    present = sum(1 for r in window_readings if not _is_missing_temp(r.get("temp_c")))
    share = present / len(window_readings)

    if share >= 0.80:
        label = "High"
    elif share >= 0.50:
        label = "Medium"
    else:
        label = "Low"
    return label, round(share, 3)


def current_lot_consumption(lot: dict[str, Any]) -> dict[str, Any]:
    """Calculate current consumed and remaining shelf life for a lot using the fixed formula."""
    readings = lot.get("readings", [])
    if len(readings) <= 1:
        step_temps: list[float | None] = []
        dt_values: list[float] = []
    else:
        step_temps = [r["temp_c"] for r in readings[1:]]
        dt_values = [float(r.get("dt_hours", 0.0)) for r in readings[1:]]

    ref_life = float(lot["ref_shelf_life_hours"])
    ref_temp = float(lot["ref_temp_c"])
    initial_consumed = float(lot.get("initial_consumed", 0.0))

    in_transit_consumed = shelf_life_consumed(step_temps, dt_values, ref_life, ref_temp)
    total_consumed = initial_consumed + in_transit_consumed
    remaining = max(0.0, min(1.0, 1.0 - total_consumed))
    filled_temps, flags = forward_fill_temperatures(
        step_temps if step_temps else [lot.get("true_temp_c", lot["setpoint_c"])],
        fallback_temp=float(lot["setpoint_c"]),
    )
    latest_temp = filled_temps[-1]
    latest_rate = rate_multiplier(latest_temp, ref_temp)

    return {
        "initial_consumed": initial_consumed,
        "in_transit_consumed": in_transit_consumed,
        "total_consumed": total_consumed,
        "remaining": remaining,
        "latest_temp_c": latest_temp,
        "latest_rate": latest_rate,
        "filled_count": sum(1 for f in flags if f == "filled"),
    }


def _lot_rng(lot: dict[str, Any], salt: str = "") -> np.random.Generator:
    """Create a reproducible RNG seeded by the lot's current physical state."""
    key = (
        f"{lot['lot_id']}|{lot.get('elapsed_hours', 0.0):.3f}|"
        f"{lot.get('cooler_status')}|{lot.get('dest_city')}|"
        f"{round(float(lot.get('true_temp_c', lot['setpoint_c'])), 2)}|{salt}"
    )
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    seed_int = int.from_bytes(digest[:8], "little")
    return np.random.default_rng(seed_int)


def simulate_monte_carlo_risk(
    consumed_so_far: float,
    current_temp_c: float,
    setpoint_c: float,
    outside_temp_c: float,
    planned_remaining_hours: float,
    ref_shelf_life_hours: float,
    ref_temp_c: float,
    cooler_status: str,
    mode: str = "transit",
    repair_delay_hours: float = 2.0,
    transfer_delay_hours: float = 1.0,
    storage_hold_hours: float = 4.0,
    n_runs: int = MONTE_CARLO_RUNS,
    rng: np.random.Generator | None = None,
) -> float:
    """
    Estimate probability (0.0 to 1.0) that total shelf life reaches 1.0 before arrival.

    Modes:
    - "transit": normal remaining transit under current cooler_status ("ok" or "fault")
    - "repair": cooler starts in fault, repaired after repair_delay_hours, then cools to setpoint
    - "cold_storage": transfer_delay_hours in current truck, then stabilized at 4 C storage
    - "sell_early": rapid transit (planned_remaining_hours) to nearby local market
    """
    if consumed_so_far >= 1.0:
        return 1.0
    if planned_remaining_hours <= 0 and mode != "cold_storage":
        return 0.0

    gen = rng if rng is not None else np.random.default_rng(123)
    dt = 0.25  # 15-minute simulation slice for smooth numerical integration

    if mode == "cold_storage":
        # Transfer delay with slight handling variance + 4 C storage stabilization window
        transfer_times = np.maximum(0.5, gen.normal(transfer_delay_hours, 0.20, size=n_runs))
        total_times = transfer_times + storage_hold_hours
    else:
        delay_factors = np.clip(gen.normal(1.0, DELAY_FACTOR_STD, size=n_runs), 0.65, 1.65)
        has_extra = gen.random(size=n_runs) < EXTRA_DELAY_PROB
        extra_delays = np.where(
            has_extra,
            gen.uniform(EXTRA_DELAY_MIN_HOURS, EXTRA_DELAY_MAX_HOURS, size=n_runs),
            0.0,
        )
        total_times = np.maximum(0.25, planned_remaining_hours * delay_factors + extra_delays)

    max_time = float(np.max(total_times))
    n_steps = max(1, int(math.ceil(max_time / dt)))

    # Sample per-run ambient uncertainty and random brief door-open events
    ambient_temps = gen.normal(outside_temp_c, 1.5, size=n_runs)
    door_event = gen.random(size=n_runs) < 0.08
    door_start_step = gen.integers(0, max(1, n_steps), size=n_runs)

    temps = np.full(n_runs, float(current_temp_c), dtype=float)
    consumed = np.full(n_runs, float(consumed_so_far), dtype=float)

    for step_idx in range(n_steps):
        t_start = step_idx * dt
        active_dt = np.clip(total_times - t_start, 0.0, dt)
        if not np.any(active_dt > 0):
            break

        noise = gen.normal(0.0, 0.35, size=n_runs)

        if mode == "cold_storage":
            in_transfer = t_start < transfer_times
            if cooler_status == "fault":
                transfer_next = ambient_temps - (ambient_temps - temps) * math.exp(
                    -dt / COOLER_FAULT_TAU_HOURS
                )
            else:
                transfer_next = setpoint_c + noise
            # Inside 4 C cold store, temperature cools quickly toward 4.0 C
            storage_next = 4.0 - (4.0 - temps) * math.exp(-dt / 0.75) + noise * 0.5
            temps = np.where(in_transfer, transfer_next, storage_next)
        elif mode == "repair":
            before_repair = t_start < repair_delay_hours
            fault_next = ambient_temps - (ambient_temps - temps) * math.exp(
                -dt / COOLER_FAULT_TAU_HOURS
            )
            repaired_next = setpoint_c - (setpoint_c - temps) * math.exp(
                -dt / COOLER_REPAIR_TAU_HOURS
            ) + noise
            temps = np.where(before_repair, fault_next, repaired_next)
        else:
            if cooler_status == "fault":
                temps = ambient_temps - (ambient_temps - temps) * math.exp(
                    -dt / COOLER_FAULT_TAU_HOURS
                ) + noise * 0.4
            else:
                door_now = door_event & (step_idx >= door_start_step) & (step_idx < door_start_step + 2)
                temps = setpoint_c + noise + np.where(door_now, 5.0, 0.0)

        rates = np.power(2.0, (temps - ref_temp_c) / 10.0)
        consumed += (active_dt / ref_shelf_life_hours) * rates

    spoiled_count = int(np.sum(consumed >= 1.0))
    return round(spoiled_count / float(n_runs), 4)


def _find_nearest_alt_market(lot: dict[str, Any]) -> tuple[str, float, float]:
    """
    Find nearest alternative buyer market (excluding both origin and current destination)
    and return (alt_city_name, dist_to_alt_km, extra_km_vs_current_leg).
    """
    curr_pos = lot["positions"][-1]
    curr_lat = float(curr_pos["lat"])
    curr_lon = float(curr_pos["lon"])
    dest_city = lot["dest_city"]
    origin_city = lot.get("origin_city")
    dest_info = CITIES[dest_city]
    dist_to_current_dest = haversine_km(curr_lat, curr_lon, dest_info["lat"], dest_info["lon"])

    candidates: list[tuple[float, str]] = []
    for city, info in CITIES.items():
        if city in (dest_city, origin_city):
            continue
        dist_km = haversine_km(curr_lat, curr_lon, info["lat"], info["lon"])
        candidates.append((dist_km, city))

    if not candidates:
        for city, info in CITIES.items():
            if city != dest_city:
                dist_km = haversine_km(curr_lat, curr_lon, info["lat"], info["lon"])
                candidates.append((dist_km, city))

    candidates.sort(key=lambda item: item[0])
    alt_dist_km, alt_city = candidates[0]
    extra_km = max(0.0, alt_dist_km - dist_to_current_dest)
    return alt_city, round(alt_dist_km, 1), round(extra_km, 1)


def evaluate_lot_options(
    lot: dict[str, Any],
    price_per_kg: float,
    outside_temp_c: float,
) -> dict[str, Any]:
    """
    Evaluate all possible next actions for a lot and apply the 5% Safety Rule.

    Safety Rule:
    1. Remove every allowed option whose spoilage_risk > 5% BEFORE comparing costs.
    2. Pick the cheapest of the remaining safe options.
    3. If EVERY allowed option has risk > 5%, pick the lowest-risk option and set
       needs_human_review = True ("NEEDS HUMAN REVIEW").
    """
    cons = current_lot_consumption(lot)
    consumed_now = cons["total_consumed"]
    remaining_now = cons["remaining"]
    current_temp = cons["latest_temp_c"]
    ref_life = float(lot["ref_shelf_life_hours"])
    ref_temp = float(lot["ref_temp_c"])
    setpoint = float(lot["setpoint_c"])
    cooler_status = lot["cooler_status"]
    lot_value = float(lot["quantity_kg"]) * float(price_per_kg)

    rem_hours = max(0.0, float(lot["planned_duration_hours"]) - float(lot["elapsed_hours"]))
    progress = float(lot.get("progress", 0.0))
    confidence_label, confidence_share = compute_data_confidence(lot)

    # If lot is already delivered or sold early, return a clean terminal summary
    if lot["status"] in ("Delivered", "Sold Early"):
        return {
            "lot_id": lot["lot_id"],
            "status": lot["status"],
            "remaining_shelf_life": remaining_now,
            "consumed_total": consumed_now,
            "spoilage_risk": 0.0 if lot["status"] == "Delivered" else 0.0,
            "risk_label": "Low",
            "expected_loss_rs": 0.0,
            "lot_value_rs": lot_value,
            "recommended_action": lot["status"],
            "target_city": lot["dest_city"],
            "est_hours": 0.0,
            "reason": f"Shipment {lot['status'].lower()} at {lot['dest_city']}.",
            "needs_human_review": False,
            "confidence": confidence_label,
            "confidence_share": confidence_share,
            "options": [],
        }

    # 1. Continue (current plan)
    risk_continue = simulate_monte_carlo_risk(
        consumed_so_far=consumed_now,
        current_temp_c=current_temp,
        setpoint_c=setpoint,
        outside_temp_c=outside_temp_c,
        planned_remaining_hours=rem_hours,
        ref_shelf_life_hours=ref_life,
        ref_temp_c=ref_temp,
        cooler_status=cooler_status,
        mode="transit",
        rng=_lot_rng(lot, "continue"),
    )
    loss_continue = risk_continue * lot_value
    options: list[dict[str, Any]] = [
        {
            "action": "Continue",
            "allowed": True,
            "not_allowed_reason": "",
            "safe": risk_continue <= RISK_LIMIT,
            "spoilage_risk": risk_continue,
            "expected_loss_rs": round(loss_continue, 2),
            "action_cost_rs": 0.0,
            "total_cost_rs": round(loss_continue, 2),
            "target_city": lot["dest_city"],
            "est_hours": round(rem_hours, 2),
            "detail": f"Stay on route to {lot['dest_city']} ({rem_hours:.1f}h remaining)",
        }
    ]

    # 2. Reroute to nearest alternative buyer market
    alt_city, alt_dist_km, extra_km = _find_nearest_alt_market(lot)
    alt_hours = round(max(1.0, alt_dist_km / ESTIMATED_HIGHWAY_SPEED_KMH), 2)
    reroute_allowed = alt_hours < rem_hours
    reroute_reason = "" if reroute_allowed else f"Nearest market ({alt_city}, {alt_hours:.1f}h) is not shorter than current leg ({rem_hours:.1f}h)"
    risk_reroute = simulate_monte_carlo_risk(
        consumed_so_far=consumed_now,
        current_temp_c=current_temp,
        setpoint_c=setpoint,
        outside_temp_c=outside_temp_c,
        planned_remaining_hours=alt_hours,
        ref_shelf_life_hours=ref_life,
        ref_temp_c=ref_temp,
        cooler_status=cooler_status,
        mode="transit",
        rng=_lot_rng(lot, "reroute"),
    )
    reroute_transport_cost = REROUTE_DISPATCH_BASE_RS + extra_km * TRANSPORT_COST_PER_KM_RS
    loss_reroute = risk_reroute * lot_value
    options.append(
        {
            "action": f"Reroute to {alt_city}",
            "action_type": "Reroute",
            "allowed": reroute_allowed,
            "not_allowed_reason": reroute_reason,
            "safe": risk_reroute <= RISK_LIMIT,
            "spoilage_risk": risk_reroute,
            "expected_loss_rs": round(loss_reroute, 2),
            "action_cost_rs": round(reroute_transport_cost, 2),
            "total_cost_rs": round(loss_reroute + reroute_transport_cost, 2),
            "target_city": alt_city,
            "est_hours": alt_hours,
            "detail": f"Divert {alt_dist_km:.0f} km to {alt_city} ({alt_hours:.1f}h)",
        }
    )

    # 3a. Sell early (15% discount, ~2.0 hours to nearest local mandi)
    sell_low_hours = 2.0
    risk_sell_low = simulate_monte_carlo_risk(
        consumed_so_far=consumed_now,
        current_temp_c=current_temp,
        setpoint_c=setpoint,
        outside_temp_c=outside_temp_c,
        planned_remaining_hours=sell_low_hours,
        ref_shelf_life_hours=ref_life,
        ref_temp_c=ref_temp,
        cooler_status=cooler_status,
        mode="sell_early",
        rng=_lot_rng(lot, "sell15"),
    )
    discount_cost_low = SELL_EARLY_DISCOUNT_LOW * lot_value
    loss_sell_low = risk_sell_low * lot_value
    options.append(
        {
            "action": "Sell early (15% discount)",
            "action_type": "Sell early",
            "discount_rate": SELL_EARLY_DISCOUNT_LOW,
            "allowed": True,
            "not_allowed_reason": "",
            "safe": risk_sell_low <= RISK_LIMIT,
            "spoilage_risk": risk_sell_low,
            "expected_loss_rs": round(loss_sell_low, 2),
            "action_cost_rs": round(discount_cost_low, 2),
            "total_cost_rs": round(loss_sell_low + discount_cost_low, 2),
            "target_city": alt_city,
            "est_hours": sell_low_hours,
            "detail": "Sell at nearest local market (~2.0h) at 15% discount",
        }
    )

    # 3b. Sell early (30% express clearance discount, ~1.2 hours to nearest local mandi)
    sell_high_hours = 1.2
    risk_sell_high = simulate_monte_carlo_risk(
        consumed_so_far=consumed_now,
        current_temp_c=current_temp,
        setpoint_c=setpoint,
        outside_temp_c=outside_temp_c,
        planned_remaining_hours=sell_high_hours,
        ref_shelf_life_hours=ref_life,
        ref_temp_c=ref_temp,
        cooler_status=cooler_status,
        mode="sell_early",
        rng=_lot_rng(lot, "sell30"),
    )
    discount_cost_high = SELL_EARLY_DISCOUNT_HIGH * lot_value
    loss_sell_high = risk_sell_high * lot_value
    options.append(
        {
            "action": "Sell early (30% discount)",
            "action_type": "Sell early",
            "discount_rate": SELL_EARLY_DISCOUNT_HIGH,
            "allowed": True,
            "not_allowed_reason": "",
            "safe": risk_sell_high <= RISK_LIMIT,
            "spoilage_risk": risk_sell_high,
            "expected_loss_rs": round(loss_sell_high, 2),
            "action_cost_rs": round(discount_cost_high, 2),
            "total_cost_rs": round(loss_sell_high + discount_cost_high, 2),
            "target_city": alt_city,
            "est_hours": sell_high_hours,
            "detail": "Express clearance (~1.2h) at local mandi at 30% discount",
        }
    )

    # 4. Move to cold storage (allowed only after 20% trip progress)
    storage_allowed = progress >= 0.20
    storage_reason = "" if storage_allowed else "Allowed only after 20% trip progress"
    risk_storage = simulate_monte_carlo_risk(
        consumed_so_far=consumed_now,
        current_temp_c=current_temp,
        setpoint_c=setpoint,
        outside_temp_c=outside_temp_c,
        planned_remaining_hours=rem_hours,
        ref_shelf_life_hours=ref_life,
        ref_temp_c=ref_temp,
        cooler_status=cooler_status,
        mode="cold_storage",
        transfer_delay_hours=1.0,
        storage_hold_hours=4.0,
        rng=_lot_rng(lot, "storage"),
    )
    energy_cost = COLD_STORAGE_KW_DRAW * COLD_STORAGE_HOLD_HOURS * ENERGY_COST_PER_KWH_RS
    storage_action_cost = COLD_STORAGE_HANDLING_COST_RS + energy_cost
    loss_storage = risk_storage * lot_value
    options.append(
        {
            "action": "Move to cold storage",
            "action_type": "Move to cold storage",
            "allowed": storage_allowed,
            "not_allowed_reason": storage_reason,
            "safe": risk_storage <= RISK_LIMIT,
            "spoilage_risk": risk_storage,
            "expected_loss_rs": round(loss_storage, 2),
            "action_cost_rs": round(storage_action_cost, 2),
            "total_cost_rs": round(loss_storage + storage_action_cost, 2),
            "target_city": lot["origin_city"],
            "est_hours": 1.0,
            "detail": "1h transfer + 4 C cold-room hold (handling + energy)",
        }
    )

    # 5. Escalate maintenance (only offered when cooler is in fault; restored in 2 hours)
    maint_allowed = cooler_status == "fault"
    maint_reason = "" if maint_allowed else "Only available when cooler is in fault"
    risk_maint = simulate_monte_carlo_risk(
        consumed_so_far=consumed_now,
        current_temp_c=current_temp,
        setpoint_c=setpoint,
        outside_temp_c=outside_temp_c,
        planned_remaining_hours=rem_hours,
        ref_shelf_life_hours=ref_life,
        ref_temp_c=ref_temp,
        cooler_status=cooler_status,
        mode="repair",
        repair_delay_hours=2.0,
        rng=_lot_rng(lot, "repair"),
    )
    loss_maint = risk_maint * lot_value
    options.append(
        {
            "action": "Escalate maintenance",
            "action_type": "Escalate maintenance",
            "allowed": maint_allowed,
            "not_allowed_reason": maint_reason,
            "safe": risk_maint <= RISK_LIMIT,
            "spoilage_risk": risk_maint,
            "expected_loss_rs": round(loss_maint, 2),
            "action_cost_rs": round(SERVICE_CALL_COST_RS, 2),
            "total_cost_rs": round(loss_maint + SERVICE_CALL_COST_RS, 2),
            "target_city": lot["dest_city"],
            "est_hours": round(rem_hours, 2),
            "detail": "Technician restores cooler in 2h; continue to destination",
        }
    )

    # Apply the Safety Rule: filter to allowed options with spoilage_risk <= 5%
    allowed_options = [opt for opt in options if opt["allowed"]]
    safe_allowed = [opt for opt in allowed_options if opt["safe"]]

    if safe_allowed:
        chosen = min(safe_allowed, key=lambda o: (o["total_cost_rs"], o["spoilage_risk"]))
        needs_review = False
    else:
        chosen = min(allowed_options, key=lambda o: (o["spoilage_risk"], o["total_cost_rs"]))
        needs_review = True

    # Build a crisp one-line plain-language reason comparing chosen option to Continue
    net_savings = loss_continue - chosen["total_cost_rs"]
    if chosen["action"] == "Continue":
        reason = (
            f"Continue to {lot['dest_city']}: {risk_continue*100:.0f}% spoilage risk "
            f"(within 5% safety limit), no intervention cost needed."
        )
    elif needs_review:
        reason = (
            f"{chosen['action']}: lowest achievable risk is {chosen['spoilage_risk']*100:.0f}% "
            f"(above 5% safety limit vs {risk_continue*100:.0f}% if continuing) — review immediately."
        )
    else:
        savings_text = f", saves {format_inr(net_savings)}" if net_savings > 0 else ""
        reason = (
            f"{chosen['action']}: {risk_continue*100:.0f}% spoilage risk on current route "
            f"vs {chosen['spoilage_risk']*100:.0f}% with action{savings_text}."
        )

    return {
        "lot_id": lot["lot_id"],
        "status": lot["status"],
        "remaining_shelf_life": remaining_now,
        "consumed_total": consumed_now,
        "spoilage_risk": risk_continue,
        "risk_label": classify_risk_label(risk_continue),
        "expected_loss_rs": round(loss_continue, 2),
        "lot_value_rs": round(lot_value, 2),
        "recommended_action": chosen["action"],
        "recommended_option": chosen,
        "target_city": chosen.get("target_city"),
        "est_hours": chosen.get("est_hours", rem_hours),
        "reason": reason,
        "needs_human_review": needs_review,
        "confidence": confidence_label,
        "confidence_share": confidence_share,
        "options": options,
    }


def _simulate_single_ground_truth_outcome(
    consumed_start: float,
    start_temp_c: float,
    setpoint_c: float,
    outside_temp_c: float,
    planned_hours: float,
    ref_life: float,
    ref_temp: float,
    cooler_status: str,
    mode: str,
    gen: np.random.Generator,
) -> int:
    """Simulate one realized trip outcome (1 = spoiled, 0 = safe arrival) for evaluation."""
    return int(
        simulate_monte_carlo_risk(
            consumed_so_far=consumed_start,
            current_temp_c=start_temp_c,
            setpoint_c=setpoint_c,
            outside_temp_c=outside_temp_c,
            planned_remaining_hours=planned_hours,
            ref_shelf_life_hours=ref_life,
            ref_temp_c=ref_temp,
            cooler_status=cooler_status,
            mode=mode,
            n_runs=1,
            rng=gen,
        )
        >= 0.5
    )


def run_policy_evaluation(
    n_lots: int = 200,
    seed: int = 2026,
    prices_by_product: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Simulate 200 realistic shipments (fixed random seed) comparing:
    - Policy A: Always Continue
    - Policy B: Follow ChillGuard's cheapest safe action

    Returns aggregate spoilage rates, financial loss, avoidable loss reduced %,
    Brier score, and calibration bucket rows (0-10%, 10-20%, ..., 90-100%).
    """
    products_df = load_products()
    product_rows = [row.to_dict() for _, row in products_df.iterrows()]
    city_names = list(CITIES.keys())
    rng = np.random.default_rng(seed)

    records: list[dict[str, Any]] = []
    for idx in range(n_lots):
        prod = product_rows[idx % len(product_rows)]
        prod_name = str(prod["product"])
        ref_life = float(prod["ref_shelf_life_hours"])
        ref_temp = float(prod["ref_temp_c"])
        price_kg = (
            float(prices_by_product[prod_name]["price_per_kg"])
            if prices_by_product and prod_name in prices_by_product
            else float(prod["default_price_per_kg"])
        )

        origin_city, dest_city = rng.choice(city_names, size=2, replace=False)
        origin_city = str(origin_city)
        dest_city = str(dest_city)
        dist_km = haversine_km(
            CITIES[origin_city]["lat"],
            CITIES[origin_city]["lon"],
            CITIES[dest_city]["lat"],
            CITIES[dest_city]["lon"],
        )
        planned_hours = round(max(6.0, min(14.0, dist_km / ESTIMATED_HIGHWAY_SPEED_KMH)), 2)
        quantity_kg = int(rng.integers(600, 2600))
        setpoint_c = 4.0 if prod_name == "Coriander" else 8.0
        # Mix healthy, aged, and faulty departures across the full risk spectrum for calibration
        scenario_roll = float(rng.random())
        has_fault = scenario_roll < 0.50
        cooler_status = "fault" if has_fault else "ok"
        outside_temp = float(rng.uniform(26.0, 36.0))
        if has_fault:
            initial_consumed = float(rng.uniform(0.70, 0.94))
            current_temp = float(setpoint_c + rng.uniform(3.0, 14.0))
        else:
            initial_consumed = float(rng.uniform(0.65, 0.96))
            current_temp = float(setpoint_c)

        # Build lightweight lot structure at decision point (mid-trip 30% progress so all options exist)
        progress = float(rng.uniform(0.22, 0.45))
        elapsed = round(planned_hours * progress, 2)
        lat = CITIES[origin_city]["lat"] + (CITIES[dest_city]["lat"] - CITIES[origin_city]["lat"]) * progress
        lon = CITIES[origin_city]["lon"] + (CITIES[dest_city]["lon"] - CITIES[origin_city]["lon"]) * progress

        synthetic_lot = {
            "lot_id": f"SIM-{idx+1:03d}",
            "product": prod_name,
            "quantity_kg": quantity_kg,
            "vehicle_id": f"SIM-V-{idx+1:03d}",
            "origin_city": origin_city,
            "dest_city": dest_city,
            "planned_duration_hours": planned_hours,
            "elapsed_hours": elapsed,
            "progress": progress,
            "status": "In Transit",
            "setpoint_c": setpoint_c,
            "cooler_status": cooler_status,
            "true_temp_c": current_temp,
            "initial_consumed": initial_consumed,
            "ref_shelf_life_hours": ref_life,
            "ref_temp_c": ref_temp,
            "readings": [
                {"elapsed_hours": 0.0, "dt_hours": 0.0, "temp_c": current_temp},
            ],
            "positions": [{"lat": lat, "lon": lon}],
        }

        decision = evaluate_lot_options(synthetic_lot, price_per_kg=price_kg, outside_temp_c=outside_temp)
        pred_risk_a = float(decision["spoilage_risk"])
        lot_value = float(quantity_kg) * price_kg

        # Ground-truth realization for Policy A (Always Continue)
        rem_hours = max(0.25, planned_hours - elapsed)
        spoiled_a = _simulate_single_ground_truth_outcome(
            consumed_start=initial_consumed,
            start_temp_c=current_temp,
            setpoint_c=setpoint_c,
            outside_temp_c=outside_temp,
            planned_hours=rem_hours,
            ref_life=ref_life,
            ref_temp=ref_temp,
            cooler_status=cooler_status,
            mode="transit",
            gen=rng,
        )
        loss_a = lot_value if spoiled_a else 0.0

        # Ground-truth realization for Policy B (ChillGuard chosen option)
        chosen = decision["recommended_option"]
        action_name = chosen["action"]
        action_cost_b = float(chosen["action_cost_rs"])
        if action_name == "Continue":
            spoiled_b = spoiled_a
        else:
            if action_name.startswith("Reroute"):
                mode_b = "transit"
            elif action_name.startswith("Sell early"):
                mode_b = "sell_early"
            elif action_name == "Move to cold storage":
                mode_b = "cold_storage"
            else:
                mode_b = "repair"
            spoiled_b = _simulate_single_ground_truth_outcome(
                consumed_start=initial_consumed,
                start_temp_c=current_temp,
                setpoint_c=setpoint_c,
                outside_temp_c=outside_temp,
                planned_hours=float(chosen["est_hours"]),
                ref_life=ref_life,
                ref_temp=ref_temp,
                cooler_status=cooler_status,
                mode=mode_b,
                gen=rng,
            )
        loss_b = (lot_value if spoiled_b else 0.0) + action_cost_b

        records.append(
            {
                "pred_risk": pred_risk_a,
                "spoiled_a": spoiled_a,
                "spoiled_b": spoiled_b,
                "loss_a": loss_a,
                "loss_b": loss_b,
                "action_b": action_name,
            }
        )

    df = pd.DataFrame(records)
    share_spoiled_a = float(df["spoiled_a"].mean())
    share_spoiled_b = float(df["spoiled_b"].mean())
    total_loss_a = float(df["loss_a"].sum())
    total_loss_b = float(df["loss_b"].sum())
    avoidable_reduced_pct = (
        max(0.0, (total_loss_a - total_loss_b) / total_loss_a * 100.0)
        if total_loss_a > 0
        else 0.0
    )
    brier_score = float(np.mean((df["pred_risk"] - df["spoiled_a"]) ** 2))

    # Calibration buckets: 0-10%, 10-20%, ..., 90-100%
    calibration_rows: list[dict[str, Any]] = []
    for low_pct in range(0, 100, 10):
        high_pct = low_pct + 10
        low_f = low_pct / 100.0
        high_f = high_pct / 100.0
        if high_pct == 100:
            bucket_df = df[(df["pred_risk"] >= low_f) & (df["pred_risk"] <= high_f)]
        else:
            bucket_df = df[(df["pred_risk"] >= low_f) & (df["pred_risk"] < high_f)]
        count = len(bucket_df)
        calibration_rows.append(
            {
                "Risk Bucket": f"{low_pct}-{high_pct}%",
                "Lots": count,
                "Mean Predicted Risk (%)": round(float(bucket_df["pred_risk"].mean() * 100.0), 1) if count else None,
                "Actual Spoiled (%)": round(float(bucket_df["spoiled_a"].mean() * 100.0), 1) if count else None,
            }
        )

    return {
        "n_lots": n_lots,
        "seed": seed,
        "share_spoiled_a": share_spoiled_a,
        "share_spoiled_b": share_spoiled_b,
        "total_loss_a_rs": round(total_loss_a, 2),
        "total_loss_b_rs": round(total_loss_b, 2),
        "avoidable_loss_reduced_pct": round(avoidable_reduced_pct, 1),
        "brier_score": round(brier_score, 4),
        "calibration_df": pd.DataFrame(calibration_rows),
        "action_counts": df["action_b"].value_counts().to_dict(),
    }
