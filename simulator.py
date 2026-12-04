# ChillGuard - Fleet simulator for vehicle routes, temperatures, faults, and sensor dropouts
"""
Simulates perishable food shipments moving on preset Indian corridors without hardware sensors.

Data contracts designed to match future real sensors and GPS trackers:
- Temperature readings: {"timestamp": str, "lot_id": str, "temp_c": float | None, "source": str}
- GPS positions: {"timestamp": str, "vehicle_id": str, "lat": float, "lon": float}
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any

import numpy as np

from data_sources import CITIES, blended_outside_temp
from engine import load_products, rate_multiplier

COOLER_FAULT_TAU_HOURS = 2.0
DOOR_OPEN_TEMP_DELTA_C = 5.0
MISSING_READING_PROB = 0.10


def _interpolate_position(
    start_lat: float,
    start_lon: float,
    end_lat: float,
    end_lon: float,
    fraction: float,
) -> tuple[float, float]:
    """Straight-line geographic interpolation between two points."""
    f = max(0.0, min(1.0, float(fraction)))
    lat = start_lat + (end_lat - start_lat) * f
    lon = start_lon + (end_lon - start_lon) * f
    return round(lat, 5), round(lon, 5)


def _compute_initial_consumed(
    pre_transit_hours: float,
    pre_transit_temp_c: float,
    ref_shelf_life_hours: float,
    ref_temp_c: float,
) -> float:
    """Compute baseline shelf-life fraction used before loading using the fixed formula."""
    if pre_transit_hours <= 0 or ref_shelf_life_hours <= 0:
        return 0.0
    return (float(pre_transit_hours) / float(ref_shelf_life_hours)) * rate_multiplier(
        pre_transit_temp_c, ref_temp_c
    )


def create_sample_lots(
    weather_by_city: dict[str, dict[str, Any]] | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """
    Create 6 realistic sample lots across all 4 products in products.csv.

    Includes coastal Karnataka and South/West Indian routes so dispatchers can
    test normal shipments, watch-level aging, and cooler fault interventions.
    """
    products_df = load_products()
    product_lookup = {
        str(row["product"]): row.to_dict() for _, row in products_df.iterrows()
    }
    weather_map = weather_by_city or {}
    base_now = datetime.now().replace(second=0, microsecond=0)

    # Pre-transit aging reflects harvest-to-packhouse staging hours before dispatch
    specs = [
        {
            "lot_id": "CG-101",
            "product": "Tomato",
            "quantity_kg": 1800,
            "vehicle_id": "KA-19-F-4102",
            "origin_city": "Mangaluru",
            "dest_city": "Bengaluru",
            "planned_duration_hours": 9.0,
            "initial_elapsed_hours": 0.5,
            "setpoint_c": 8.0,
            "cooler_status": "ok",
            "pre_transit_hours": 106.0,
            "pre_transit_temp_c": 22.0,
        },
        {
            "lot_id": "CG-102",
            "product": "Banana",
            "quantity_kg": 2400,
            "vehicle_id": "KA-09-M-2284",
            "origin_city": "Mysuru",
            "dest_city": "Chennai",
            "planned_duration_hours": 12.0,
            "initial_elapsed_hours": 2.0,
            "setpoint_c": 8.0,
            "cooler_status": "ok",
            "pre_transit_hours": 70.0,
            "pre_transit_temp_c": 24.0,
        },
        {
            "lot_id": "CG-103",
            "product": "Green Chilli",
            "quantity_kg": 1350,
            "vehicle_id": "KA-25-G-7710",
            "origin_city": "Hubballi",
            "dest_city": "Pune",
            "planned_duration_hours": 10.0,
            "initial_elapsed_hours": 1.5,
            "setpoint_c": 8.0,
            "cooler_status": "ok",
            "pre_transit_hours": 80.0,
            "pre_transit_temp_c": 18.0,
        },
        {
            "lot_id": "CG-104",
            "product": "Coriander",
            "quantity_kg": 750,
            "vehicle_id": "KA-01-C-9053",
            "origin_city": "Bengaluru",
            "dest_city": "Hyderabad",
            "planned_duration_hours": 11.0,
            "initial_elapsed_hours": 2.5,
            "setpoint_c": 4.0,
            "cooler_status": "fault",
            "pre_transit_hours": 21.0,
            "pre_transit_temp_c": 14.0,
        },
        {
            "lot_id": "CG-105",
            "product": "Tomato",
            "quantity_kg": 2100,
            "vehicle_id": "KA-19-T-6618",
            "origin_city": "Mangaluru",
            "dest_city": "Pune",
            "planned_duration_hours": 14.0,
            "initial_elapsed_hours": 3.0,
            "setpoint_c": 8.0,
            "cooler_status": "ok",
            "pre_transit_hours": 115.2,
            "pre_transit_temp_c": 22.0,
        },
        {
            "lot_id": "CG-106",
            "product": "Coriander",
            "quantity_kg": 600,
            "vehicle_id": "TN-02-R-5512",
            "origin_city": "Chennai",
            "dest_city": "Bengaluru",
            "planned_duration_hours": 8.0,
            "initial_elapsed_hours": 1.0,
            "setpoint_c": 4.0,
            "cooler_status": "ok",
            "pre_transit_hours": 28.0,
            "pre_transit_temp_c": 14.0,
        },
    ]

    rng = np.random.default_rng(seed)
    lots: list[dict[str, Any]] = []

    for spec in specs:
        prod_info = product_lookup[spec["product"]]
        orig = CITIES[spec["origin_city"]]
        dest = CITIES[spec["dest_city"]]
        init_elapsed = float(spec["initial_elapsed_hours"])
        departure_dt = base_now - timedelta(hours=init_elapsed)
        initial_consumed = _compute_initial_consumed(
            spec["pre_transit_hours"],
            spec["pre_transit_temp_c"],
            float(prod_info["ref_shelf_life_hours"]),
            float(prod_info["ref_temp_c"]),
        )

        lot: dict[str, Any] = {
            "lot_id": spec["lot_id"],
            "product": spec["product"],
            "quantity_kg": int(spec["quantity_kg"]),
            "vehicle_id": spec["vehicle_id"],
            "origin_city": spec["origin_city"],
            "dest_city": spec["dest_city"],
            "original_dest_city": spec["dest_city"],
            "route_origin_lat": float(orig["lat"]),
            "route_origin_lon": float(orig["lon"]),
            "route_dest_lat": float(dest["lat"]),
            "route_dest_lon": float(dest["lon"]),
            "route_start_elapsed_hours": 0.0,
            "route_duration_hours": float(spec["planned_duration_hours"]),
            "planned_duration_hours": float(spec["planned_duration_hours"]),
            "departure_time": departure_dt,
            "sim_time": departure_dt,
            "elapsed_hours": 0.0,
            "progress": 0.0,
            "status": "In Transit",
            "rerouted": False,
            "reroute_path_history": [],
            "sold_discount": 0.0,
            "sold_value_rs": None,
            "setpoint_c": float(spec["setpoint_c"]),
            "cooler_status": spec["cooler_status"],
            "door_open_remaining_min": 0.0,
            "true_temp_c": float(spec["setpoint_c"]),
            "dt_hours": 10.0 / 60.0,  # baseline step length matches default 10-min tick
            "pre_transit_hours": float(spec["pre_transit_hours"]),
            "pre_transit_temp_c": float(spec["pre_transit_temp_c"]),
            "initial_consumed": float(initial_consumed),
            "ref_shelf_life_hours": float(prod_info["ref_shelf_life_hours"]),
            "ref_temp_c": float(prod_info["ref_temp_c"]),
            "safe_max_temp_c": float(prod_info["safe_max_temp_c"]),
            "default_price_per_kg": float(prod_info["default_price_per_kg"]),
            "readings": [],
            "positions": [],
            "last_action_taken": None,
        }

        # Seed initial baseline reading at departure, then advance up to initial_elapsed_hours
        dep_lat, dep_lon = _interpolate_position(
            lot["route_origin_lat"],
            lot["route_origin_lon"],
            lot["route_dest_lat"],
            lot["route_dest_lon"],
            0.0,
        )
        lot["readings"].append(
            {
                "timestamp": departure_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "lot_id": lot["lot_id"],
                "temp_c": round(lot["true_temp_c"], 2),
                "source": "simulated_logger",
                "elapsed_hours": 0.0,
                "dt_hours": 0.0,
            }
        )
        lot["positions"].append(
            {
                "timestamp": departure_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "vehicle_id": lot["vehicle_id"],
                "lat": dep_lat,
                "lon": dep_lon,
            }
        )

        # Replay initial elapsed steps in 10-minute increments so charts start populated
        initial_steps = int(round(init_elapsed * 60.0 / 10.0))
        for _ in range(initial_steps):
            step_lot(lot, tick_minutes=10, weather_by_city=weather_map, rng=rng)

        lots.append(lot)

    return lots


def step_lot(
    lot: dict[str, Any],
    tick_minutes: int,
    weather_by_city: dict[str, dict[str, Any]] | None = None,
    rng: np.random.Generator | None = None,
) -> None:
    """
    Advance a single lot by tick_minutes of simulated time.

    Updates GPS position, internal cargo temperature, door-open timer,
    and appends new reading + position records.
    """
    if lot["status"] in ("Delivered", "Sold Early"):
        return

    generator = rng if rng is not None else np.random.default_rng()
    weather_map = weather_by_city or {}
    dt_hours = float(tick_minutes) / 60.0

    new_elapsed = min(float(lot["planned_duration_hours"]), float(lot["elapsed_hours"]) + dt_hours)
    actual_dt = new_elapsed - float(lot["elapsed_hours"])
    if actual_dt <= 0:
        return

    lot["elapsed_hours"] = round(new_elapsed, 4)
    lot["sim_time"] = lot["departure_time"] + timedelta(hours=lot["elapsed_hours"])
    ts_str = lot["sim_time"].strftime("%Y-%m-%d %H:%M:%S")

    # Calculate straight-line progress along the active route segment and overall trip
    seg_dur = max(0.01, float(lot["route_duration_hours"]))
    seg_elapsed = lot["elapsed_hours"] - float(lot["route_start_elapsed_hours"])
    seg_progress = max(0.0, min(1.0, seg_elapsed / seg_dur))
    total_dur = max(0.01, float(lot["planned_duration_hours"]))
    lot["progress"] = round(max(0.0, min(1.0, lot["elapsed_hours"] / total_dur)), 4)

    lat, lon = _interpolate_position(
        lot["route_origin_lat"],
        lot["route_origin_lon"],
        lot["route_dest_lat"],
        lot["route_dest_lon"],
        seg_progress,
    )
    lot["positions"].append(
        {
            "timestamp": ts_str,
            "vehicle_id": lot["vehicle_id"],
            "lat": lat,
            "lon": lon,
        }
    )

    # Simulate cargo air temperature inside the reefer box
    outside_temp, _, _ = blended_outside_temp(
        lot["origin_city"], lot["dest_city"], seg_progress, weather_map
    )
    prev_temp = float(lot["true_temp_c"])
    noise = float(generator.normal(0.0, 0.3))

    if lot["cooler_status"] == "fault":
        # Exponential approach toward ambient outside temperature with tau ~ 2 hours
        next_temp = outside_temp - (outside_temp - prev_temp) * math.exp(
            -actual_dt / COOLER_FAULT_TAU_HOURS
        ) + noise * 0.6
    else:
        # Healthy cooler holds near setpoint
        next_temp = float(lot["setpoint_c"]) + noise

    # Add temporary +5 C spike when a door-open event is active
    if float(lot.get("door_open_remaining_min", 0.0)) > 0.0:
        next_temp += DOOR_OPEN_TEMP_DELTA_C
        lot["door_open_remaining_min"] = max(
            0.0, float(lot["door_open_remaining_min"]) - float(tick_minutes)
        )

    next_temp = round(max(-2.0, min(48.0, next_temp)), 2)
    lot["true_temp_c"] = next_temp

    # Mimic cheap telemetry loggers dropping ~10% of readings randomly
    is_dropped = float(generator.random()) < MISSING_READING_PROB
    lot["readings"].append(
        {
            "timestamp": ts_str,
            "lot_id": lot["lot_id"],
            "temp_c": None if is_dropped else next_temp,
            "source": "missing" if is_dropped else "simulated_logger",
            "elapsed_hours": lot["elapsed_hours"],
            "dt_hours": actual_dt,
        }
    )

    if seg_progress >= 1.0 - 1e-6:
        lot["progress"] = 1.0
        lot["status"] = "Delivered"


def step_fleet(
    lots: list[dict[str, Any]],
    tick_minutes: int,
    weather_by_city: dict[str, dict[str, Any]] | None = None,
    rng: np.random.Generator | None = None,
) -> None:
    """Advance every active lot in the fleet by one simulation tick."""
    generator = rng if rng is not None else np.random.default_rng()
    for lot in lots:
        step_lot(lot, tick_minutes=tick_minutes, weather_by_city=weather_by_city, rng=generator)


def trigger_cooler_fault(lot: dict[str, Any]) -> None:
    """Inject a refrigeration fault on the selected lot."""
    if lot["status"] not in ("Delivered", "Sold Early"):
        lot["cooler_status"] = "fault"


def trigger_door_open(lot: dict[str, Any], duration_minutes: float = 20.0) -> None:
    """Inject a temporary +5 C door-open event for 15-30 minutes (default 20 min)."""
    if lot["status"] not in ("Delivered", "Sold Early"):
        lot["door_open_remaining_min"] = float(duration_minutes)


def apply_reroute(lot: dict[str, Any], new_dest_city: str, new_remaining_hours: float) -> None:
    """
    Reroute an active vehicle from its CURRENT position to an alternative buyer market.
    """
    if new_dest_city not in CITIES:
        raise ValueError(f"Unknown destination city '{new_dest_city}'")

    curr_pos = lot["positions"][-1]
    curr_lat = float(curr_pos["lat"])
    curr_lon = float(curr_pos["lon"])
    dest = CITIES[new_dest_city]

    # Store previous planned segment so the map can show what changed if helpful
    lot["reroute_path_history"].append(
        {
            "from": [curr_lon, curr_lat],
            "to": [float(dest["lon"]), float(dest["lat"])],
            "dest_city": new_dest_city,
        }
    )

    lot["rerouted"] = True
    lot["dest_city"] = new_dest_city
    lot["route_origin_lat"] = curr_lat
    lot["route_origin_lon"] = curr_lon
    lot["route_dest_lat"] = float(dest["lat"])
    lot["route_dest_lon"] = float(dest["lon"])
    lot["route_start_elapsed_hours"] = float(lot["elapsed_hours"])
    lot["route_duration_hours"] = max(0.25, float(new_remaining_hours))
    lot["planned_duration_hours"] = float(lot["elapsed_hours"]) + lot["route_duration_hours"]
    lot["progress"] = round(lot["elapsed_hours"] / lot["planned_duration_hours"], 4)
    lot["last_action_taken"] = f"Rerouted to {new_dest_city}"


def create_custom_lot(
    lot_id: str,
    product: str,
    quantity_kg: int,
    vehicle_id: str,
    origin_city: str,
    dest_city: str,
    planned_duration_hours: float,
    setpoint_c: float,
    cooler_status: str = "ok",
) -> dict[str, Any]:
    """Create a new user-added shipment lot ready for tracking."""
    products_df = load_products()
    match = products_df[products_df["product"] == product]
    if match.empty:
        raise ValueError(f"Unknown product '{product}'")
    prod_info = match.iloc[0].to_dict()
    orig = CITIES[origin_city]
    dest = CITIES[dest_city]
    now = datetime.now().replace(second=0, microsecond=0)

    # Freshly dispatched batch starts with minimal pre-transit consumption (12h shed staging)
    initial_consumed = _compute_initial_consumed(
        12.0,
        float(prod_info["ref_temp_c"]) + 4.0,
        float(prod_info["ref_shelf_life_hours"]),
        float(prod_info["ref_temp_c"]),
    )

    return {
        "lot_id": lot_id.strip(),
        "product": product,
        "quantity_kg": int(quantity_kg),
        "vehicle_id": vehicle_id.strip(),
        "origin_city": origin_city,
        "dest_city": dest_city,
        "original_dest_city": dest_city,
        "route_origin_lat": float(orig["lat"]),
        "route_origin_lon": float(orig["lon"]),
        "route_dest_lat": float(dest["lat"]),
        "route_dest_lon": float(dest["lon"]),
        "route_start_elapsed_hours": 0.0,
        "route_duration_hours": float(planned_duration_hours),
        "planned_duration_hours": float(planned_duration_hours),
        "departure_time": now,
        "sim_time": now,
        "elapsed_hours": 0.0,
        "progress": 0.0,
        "status": "In Transit",
        "rerouted": False,
        "reroute_path_history": [],
        "sold_discount": 0.0,
        "sold_value_rs": None,
        "setpoint_c": float(setpoint_c),
        "cooler_status": cooler_status,
        "door_open_remaining_min": 0.0,
        "true_temp_c": float(setpoint_c),
        "dt_hours": 10.0 / 60.0,
        "pre_transit_hours": 12.0,
        "pre_transit_temp_c": float(prod_info["ref_temp_c"]) + 4.0,
        "initial_consumed": float(initial_consumed),
        "ref_shelf_life_hours": float(prod_info["ref_shelf_life_hours"]),
        "ref_temp_c": float(prod_info["ref_temp_c"]),
        "safe_max_temp_c": float(prod_info["safe_max_temp_c"]),
        "default_price_per_kg": float(prod_info["default_price_per_kg"]),
        "readings": [
            {
                "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
                "lot_id": lot_id.strip(),
                "temp_c": float(setpoint_c),
                "source": "simulated_logger",
                "elapsed_hours": 0.0,
                "dt_hours": 0.0,
            }
        ],
        "positions": [
            {
                "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
                "vehicle_id": vehicle_id.strip(),
                "lat": float(orig["lat"]),
                "lon": float(orig["lon"]),
            }
        ],
        "last_action_taken": None,
    }


def get_lot_temperature_series(lot: dict[str, Any]) -> tuple[list[float | None], list[float]]:
    """
    Extract reading temperatures and exact step durations (hours) for engine.py.
    Skips the initial t=0 anchor when computing step deltas so sum of dt_hours equals elapsed_hours.
    """
    readings = lot["readings"]
    if len(readings) <= 1:
        return [], []
    step_readings = [r["temp_c"] for r in readings[1:]]
    dt_values = [float(r.get("dt_hours", 0.0)) for r in readings[1:]]
    return step_readings, dt_values


if __name__ == "__main__":
    # Stage 4 check: print positions and temperatures at hours 0, 1, and 2
    sample_lots = create_sample_lots(seed=42)
    rng_test = np.random.default_rng(7)
    print("ChillGuard Simulator Check (Hours 0, 1, 2)")
    for hour in (0, 1, 2):
        print(f"\n--- Simulation +{hour} hour(s) ---")
        for lot_item in sample_lots:
            pos = lot_item["positions"][-1]
            latest_read = lot_item["readings"][-1]
            print(
                f"{lot_item['lot_id']} ({lot_item['product']}, {lot_item['vehicle_id']}): "
                f"lat={pos['lat']:.4f}, lon={pos['lon']:.4f}, progress={lot_item['progress']*100:.1f}%, "
                f"logged_temp={latest_read['temp_c']} C (true={lot_item['true_temp_c']} C, cooler={lot_item['cooler_status']})"
            )
        if hour < 2:
            # Advance 60 minutes (6 ticks of 10 minutes)
            for _ in range(6):
                step_fleet(sample_lots, tick_minutes=10, rng=rng_test)
