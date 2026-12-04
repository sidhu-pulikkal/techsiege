# ChillGuard - Live weather, mandi price API integration, caching, and fallbacks
"""
Fetches real weather from OpenWeatherMap and mandi prices from data.gov.in (Agmarknet),
with disk caching in ./cache and safe fallbacks whenever an API key is inactive or offline.

Key terms explained:
- Cache: temporarily saved API answers on disk so we do not hit rate limits or reload slowly.
- Fallback: a safe backup value used automatically if an external server times out or rejects a key.
- Quintal: an Indian agricultural weight unit equal to 100 kilograms.
"""

from __future__ import annotations

import json
import math
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "cache"
WEATHER_CACHE_FILE = CACHE_DIR / "weather.json"
PRICES_CACHE_FILE = CACHE_DIR / "prices.json"
PRODUCTS_CSV_FILE = BASE_DIR / "products.csv"

API_TIMEOUT_SECONDS = 8
WEATHER_CACHE_TTL_SECONDS = 10 * 60   # 10 minutes
PRICE_CACHE_TTL_SECONDS = 60 * 60     # 1 hour
FALLBACK_OUTSIDE_TEMP_C = 30.0
DEFAULT_HTTP_HEADERS = {
    "User-Agent": "ChillGuard/1.0",
    "Accept": "application/json",
}

OPENWEATHER_CURRENT_URL = "https://api.openweathermap.org/data/2.5/weather"
OPENWEATHER_FORECAST_URL = "https://api.openweathermap.org/data/2.5/forecast"
DATA_GOV_AGMARKNET_URL = "https://api.data.gov.in/resource/9ef84268-d588-465a-a308-a864a43d0070"

# Preset Indian logistics cities with coordinates and state for mandi filtering
CITIES: dict[str, dict[str, Any]] = {
    "Bengaluru": {"lat": 12.9716, "lon": 77.5946, "state": "Karnataka"},
    "Mysuru": {"lat": 12.2958, "lon": 76.6394, "state": "Karnataka"},
    "Hubballi": {"lat": 15.3647, "lon": 75.1240, "state": "Karnataka"},
    "Mangaluru": {"lat": 12.9141, "lon": 74.8560, "state": "Karnataka"},
    "Pune": {"lat": 18.5204, "lon": 73.8567, "state": "Maharashtra"},
    "Hyderabad": {"lat": 17.3850, "lon": 78.4867, "state": "Telangana"},
    "Chennai": {"lat": 13.0827, "lon": 80.2707, "state": "Tamil Nadu"},
}


def _load_env() -> None:
    """Load environment variables from .env without ever exposing their values."""
    load_dotenv(BASE_DIR / ".env", override=False)


def get_api_key_status() -> dict[str, bool]:
    """Return yes/no booleans showing whether required API keys are loaded."""
    _load_env()
    return {
        "OPENWEATHER_API_KEY": bool(os.getenv("OPENWEATHER_API_KEY", "").strip()),
        "DATA_GOV_API_KEY": bool(os.getenv("DATA_GOV_API_KEY", "").strip()),
    }


def _now_iso() -> str:
    """Return local timestamp formatted cleanly for display."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate straight-line great-circle distance in kilometers between two coordinates."""
    radius_km = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    return 2.0 * radius_km * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def _read_json_cache(file_path: Path) -> dict[str, Any]:
    """Safely read a JSON cache file, returning an empty dict on error or absence."""
    if not file_path.exists():
        return {}
    try:
        with file_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
            return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _write_json_cache(file_path: Path, data: dict[str, Any]) -> None:
    """Safely write a JSON cache file inside ./cache."""
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with file_path.open("w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
    except OSError:
        pass


def _load_products_table() -> pd.DataFrame:
    """Read products.csv and strip whitespace from column names and text fields."""
    df = pd.read_csv(PRODUCTS_CSV_FILE)
    df.columns = [c.strip() for c in df.columns]
    for col in ("product", "api_commodity_name"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    return df


def _safe_error_label(exc: Exception) -> str:
    """Convert an exception into a short message guaranteed to contain no URLs or secrets."""
    if isinstance(exc, requests.Timeout):
        return "Request timed out (8s)"
    if isinstance(exc, requests.ConnectionError):
        return "Network unavailable"
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return f"HTTP {exc.response.status_code}"
    return exc.__class__.__name__


def get_city_weather(city_name: str, force_refresh: bool = False) -> dict[str, Any]:
    """
    Get current weather and 3-hour forecast temps for a preset city.

    Uses a 10-minute disk cache. Falls back to 30 C ('estimated') on any API failure.
    """
    _load_env()
    if city_name not in CITIES:
        return {
            "city": city_name,
            "temp_c": FALLBACK_OUTSIDE_TEMP_C,
            "humidity": None,
            "description": "Unknown city fallback",
            "forecast_temps": [FALLBACK_OUTSIDE_TEMP_C],
            "source": "estimated",
            "fetched_at": _now_iso(),
            "status_note": f"City '{city_name}' not in preset table",
        }

    cache = _read_json_cache(WEATHER_CACHE_FILE)
    entry = cache.get(city_name)
    now_epoch = time.time()

    if (
        not force_refresh
        and isinstance(entry, dict)
        and (now_epoch - float(entry.get("fetched_epoch", 0))) < WEATHER_CACHE_TTL_SECONDS
    ):
        cached_copy = dict(entry)
        cached_copy["source"] = "cached"
        return cached_copy

    api_key = os.getenv("OPENWEATHER_API_KEY", "").strip()
    if not api_key:
        return {
            "city": city_name,
            "temp_c": FALLBACK_OUTSIDE_TEMP_C,
            "humidity": None,
            "description": "Estimated (API key missing)",
            "forecast_temps": [FALLBACK_OUTSIDE_TEMP_C] * 4,
            "source": "estimated",
            "fetched_at": _now_iso(),
            "status_note": "OPENWEATHER_API_KEY missing in .env",
        }

    coords = CITIES[city_name]
    params = {
        "lat": coords["lat"],
        "lon": coords["lon"],
        "appid": api_key,
        "units": "metric",
    }

    try:
        curr_resp = requests.get(
            OPENWEATHER_CURRENT_URL,
            params=params,
            headers=DEFAULT_HTTP_HEADERS,
            timeout=API_TIMEOUT_SECONDS,
        )
        if curr_resp.status_code != 200:
            note = f"OpenWeatherMap HTTP {curr_resp.status_code}"
            if curr_resp.status_code == 401:
                note = "OpenWeatherMap HTTP 401 (key inactive or invalid)"
            return {
                "city": city_name,
                "temp_c": FALLBACK_OUTSIDE_TEMP_C,
                "humidity": None,
                "description": "Estimated ambient fallback",
                "forecast_temps": [FALLBACK_OUTSIDE_TEMP_C] * 4,
                "source": "estimated",
                "fetched_at": _now_iso(),
                "status_note": note,
            }

        curr_json = curr_resp.json()
        main_block = curr_json.get("main", {})
        weather_list = curr_json.get("weather", [])
        temp_c = float(main_block["temp"])
        humidity = main_block.get("humidity")
        description = weather_list[0].get("description", "clear") if weather_list else "clear"

        # Fetch 3-hour forecast; if forecast call fails, degrade gracefully to current temp
        forecast_temps: list[float] = []
        try:
            fc_resp = requests.get(
                OPENWEATHER_FORECAST_URL,
                params=params,
                headers=DEFAULT_HTTP_HEADERS,
                timeout=API_TIMEOUT_SECONDS,
            )
            if fc_resp.status_code == 200:
                fc_json = fc_resp.json()
                for item in fc_json.get("list", [])[:8]:
                    f_temp = item.get("main", {}).get("temp")
                    if f_temp is not None:
                        forecast_temps.append(float(f_temp))
        except requests.RequestException:
            pass

        if not forecast_temps:
            forecast_temps = [temp_c]

        result = {
            "city": city_name,
            "temp_c": round(temp_c, 2),
            "humidity": int(humidity) if humidity is not None else None,
            "description": str(description),
            "forecast_temps": forecast_temps,
            "source": "live",
            "fetched_at": _now_iso(),
            "fetched_epoch": now_epoch,
            "status_note": "OK",
        }
        cache[city_name] = result
        _write_json_cache(WEATHER_CACHE_FILE, cache)
        return result

    except (requests.RequestException, KeyError, TypeError, ValueError) as exc:
        return {
            "city": city_name,
            "temp_c": FALLBACK_OUTSIDE_TEMP_C,
            "humidity": None,
            "description": "Estimated ambient fallback",
            "forecast_temps": [FALLBACK_OUTSIDE_TEMP_C] * 4,
            "source": "estimated",
            "fetched_at": _now_iso(),
            "status_note": _safe_error_label(exc),
        }


def fetch_weather_for_lots(lots: list[dict[str, Any]], force_refresh: bool = False) -> dict[str, dict[str, Any]]:
    """Fetch weather ONLY for the unique origin and destination cities used by active lots."""
    unique_cities: list[str] = []
    for lot in lots:
        for key in ("origin_city", "dest_city", "reroute_city"):
            city = lot.get(key)
            if city and city in CITIES and city not in unique_cities:
                unique_cities.append(city)
    return {city: get_city_weather(city, force_refresh=force_refresh) for city in unique_cities}


def blended_outside_temp(
    origin_city: str,
    dest_city: str,
    progress: float,
    weather_by_city: dict[str, dict[str, Any]],
) -> tuple[float, str, str]:
    """
    Blend origin and destination outside temperatures by trip progress (0.0 to 1.0).

    Returns:
        (outside_temp_c, combined_source_label, fetched_at_text)
    """
    p = max(0.0, min(1.0, float(progress)))
    w_orig = weather_by_city.get(origin_city) or {"temp_c": FALLBACK_OUTSIDE_TEMP_C, "source": "estimated", "fetched_at": _now_iso()}
    w_dest = weather_by_city.get(dest_city) or {"temp_c": FALLBACK_OUTSIDE_TEMP_C, "source": "estimated", "fetched_at": _now_iso()}

    blended = (1.0 - p) * float(w_orig["temp_c"]) + p * float(w_dest["temp_c"])
    sources = {w_orig.get("source", "estimated"), w_dest.get("source", "estimated")}
    if "estimated" in sources:
        label = "estimated"
    elif "cached" in sources:
        label = "cached"
    else:
        label = "live"

    fetched_at = w_dest.get("fetched_at") or w_orig.get("fetched_at") or _now_iso()
    return round(blended, 2), label, str(fetched_at)


def _parse_arrival_date(date_str: Any) -> datetime:
    """Parse arrival_date strings from data.gov.in (typically DD/MM/YYYY)."""
    text = str(date_str or "").strip()
    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return datetime.min


def _parse_positive_number(value: Any) -> float | None:
    """Convert modal_price string to float if it is a valid positive number."""
    if value is None:
        return None
    try:
        num = float(str(value).strip())
        if math.isnan(num) or num <= 0:
            return None
        return num
    except (TypeError, ValueError):
        return None


def _extract_median_price_from_records(records: list[dict[str, Any]]) -> tuple[float | None, str | None, dict[str, Any] | None]:
    """
    Keep records from the most recent arrival_date with valid modal_price,
    and return (median_price_per_kg, arrival_date_str, first_raw_record).
    """
    if not records:
        return None, None, None

    first_raw = dict(records[0])
    valid_rows: list[tuple[datetime, str, float]] = []
    for rec in records:
        modal = _parse_positive_number(rec.get("modal_price"))
        if modal is None:
            continue
        date_text = str(rec.get("arrival_date", "")).strip()
        parsed_dt = _parse_arrival_date(date_text)
        valid_rows.append((parsed_dt, date_text, modal))

    if not valid_rows:
        return None, None, first_raw

    latest_dt = max(row[0] for row in valid_rows)
    latest_rows = [row for row in valid_rows if row[0] == latest_dt]
    median_quintal = float(np.median([row[2] for row in latest_rows]))
    price_per_kg = round(median_quintal / 100.0, 2)
    latest_date_str = latest_rows[0][1]
    return price_per_kg, latest_date_str, first_raw


def get_product_price(
    product_name: str,
    state: str | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """
    Fetch mandi modal price (Rs/kg) for a product from data.gov.in.

    Resolution order:
    1. Fresh cache (<= 1 hour)
    2. Live API query filtered by state + commodity
    3. Live API query by commodity without state filter
    4. Last saved value in cache/prices.json (even if stale)
    5. default_price_per_kg from products.csv
    """
    _load_env()
    products_df = _load_products_table()
    match = products_df[products_df["product"].str.lower() == product_name.strip().lower()]
    if match.empty:
        raise ValueError(f"Unknown product '{product_name}' in products.csv")

    row = match.iloc[0]
    commodity = str(row["api_commodity_name"]).strip()
    default_price = float(row["default_price_per_kg"])
    cache_key = f"{commodity}|{state or 'ALL'}"
    fallback_cache_key = f"{commodity}|ALL"

    cache = _read_json_cache(PRICES_CACHE_FILE)
    now_epoch = time.time()

    existing = cache.get(cache_key)
    if (
        not force_refresh
        and isinstance(existing, dict)
        and (now_epoch - float(existing.get("fetched_epoch", 0))) < PRICE_CACHE_TTL_SECONDS
    ):
        cached_copy = dict(existing)
        cached_copy["source"] = "cached"
        return cached_copy

    api_key = os.getenv("DATA_GOV_API_KEY", "").strip()
    status_note = "OK"
    first_raw_record: dict[str, Any] | None = None

    if api_key:
        queries: list[dict[str, Any]] = []
        if state:
            queries.append(
                {
                    "api-key": api_key,
                    "format": "json",
                    "limit": 100,
                    "filters[state]": state,
                    "filters[commodity]": commodity,
                }
            )
        queries.append(
            {
                "api-key": api_key,
                "format": "json",
                "limit": 100,
                "filters[commodity]": commodity,
            }
        )

        for idx, params in enumerate(queries):
            used_state_filter = "filters[state]" in params
            try:
                resp = requests.get(
                    DATA_GOV_AGMARKNET_URL,
                    params=params,
                    headers=DEFAULT_HTTP_HEADERS,
                    timeout=API_TIMEOUT_SECONDS,
                )
                if resp.status_code != 200:
                    status_note = f"data.gov.in HTTP {resp.status_code}"
                    continue
                payload = resp.json()
                records = payload.get("records", [])
                if records and first_raw_record is None:
                    first_raw_record = dict(records[0])
                price_kg, arr_date, raw_rec = _extract_median_price_from_records(records)
                if raw_rec and first_raw_record is None:
                    first_raw_record = raw_rec
                if price_kg is not None:
                    scope = state if used_state_filter else "All India"
                    result = {
                        "product": str(row["product"]),
                        "commodity": commodity,
                        "state_requested": state or "All India",
                        "market_scope": scope,
                        "price_per_kg": price_kg,
                        "arrival_date": arr_date,
                        "source": "live",
                        "fetched_at": _now_iso(),
                        "fetched_epoch": now_epoch,
                        "status_note": f"OK ({scope})" if idx == 0 else "OK (fallback without state filter)",
                        "first_raw_record": first_raw_record,
                    }
                    cache[cache_key] = result
                    if not used_state_filter:
                        cache[fallback_cache_key] = result
                    _write_json_cache(PRICES_CACHE_FILE, cache)
                    return result
                status_note = "No valid modal_price records returned"
            except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
                status_note = _safe_error_label(exc)
    else:
        status_note = "DATA_GOV_API_KEY missing in .env"

    # Step 4: Fall back to last saved cache entry (state-specific, then all-India, then any matching commodity)
    for key_candidate in [cache_key, fallback_cache_key]:
        stale_entry = cache.get(key_candidate)
        if isinstance(stale_entry, dict) and stale_entry.get("price_per_kg") is not None:
            stale_copy = dict(stale_entry)
            stale_copy["source"] = "cached"
            stale_copy["status_note"] = f"Using cached value ({status_note})"
            return stale_copy

    for val in cache.values():
        if isinstance(val, dict) and val.get("commodity") == commodity and val.get("price_per_kg") is not None:
            stale_copy = dict(val)
            stale_copy["source"] = "cached"
            stale_copy["status_note"] = f"Using cached value ({status_note})"
            return stale_copy

    # Step 5: Default fallback from products.csv
    return {
        "product": str(row["product"]),
        "commodity": commodity,
        "state_requested": state or "All India",
        "market_scope": "products.csv default",
        "price_per_kg": default_price,
        "arrival_date": None,
        "source": "default",
        "fetched_at": _now_iso(),
        "status_note": status_note,
        "first_raw_record": first_raw_record,
    }


def fetch_all_product_prices(default_state: str = "Karnataka", force_refresh: bool = False) -> dict[str, dict[str, Any]]:
    """Fetch prices for every product listed in products.csv."""
    products_df = _load_products_table()
    results: dict[str, dict[str, Any]] = {}
    for _, row in products_df.iterrows():
        prod = str(row["product"])
        results[prod] = get_product_price(prod, state=default_state, force_refresh=force_refresh)
    return results


def get_first_raw_price_record() -> dict[str, Any] | None:
    """Return the first raw Agmarknet price record stored in cache for sidebar diagnostics."""
    cache = _read_json_cache(PRICES_CACHE_FILE)
    for val in cache.values():
        if isinstance(val, dict) and isinstance(val.get("first_raw_record"), dict):
            return val["first_raw_record"]
    return None


if __name__ == "__main__":
    print("ChillGuard Data Sources Check")
    print("API Keys Loaded:", get_api_key_status())
    print("\n--- Weather Check (Bengaluru) ---")
    weather_sample = get_city_weather("Bengaluru", force_refresh=True)
    print(
        f"Bengaluru: {weather_sample['temp_c']} C | "
        f"{weather_sample['description']} | "
        f"source={weather_sample['source']} | fetched_at={weather_sample['fetched_at']} | "
        f"note={weather_sample['status_note']}"
    )

    print("\n--- Mandi Prices Check (Karnataka) ---")
    prices = fetch_all_product_prices(default_state="Karnataka", force_refresh=True)
    for prod, info in prices.items():
        print(
            f"{prod}: Rs {info['price_per_kg']}/kg | "
            f"source={info['source']} | arrival_date={info.get('arrival_date')} | "
            f"fetched_at={info['fetched_at']} | note={info['status_note']}"
        )
