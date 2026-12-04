# ChillGuard

**Cold-chain and food-loss decision system**

ChillGuard helps perishable food dispatchers and cold-store operators track shipments, monitor cumulative shelf-life loss under temperature excursions, predict spoilage risk using Monte Carlo simulation, and pick the cheapest safe intervention before food spoils.

---

## How to Install

1. Ensure **Python 3.10+** is installed.
2. From the `chillguard` project folder, create and activate a virtual environment (or use your environment):
   ```powershell
   python -m venv ..\.venv_chillguard
   ..\.venv_chillguard\Scripts\Activate.ps1
   ```
3. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
4. Verify `.env` exists in the `chillguard` folder with `DATA_GOV_API_KEY` and `OPENWEATHER_API_KEY` (never commit `.env` to Git; it is listed in `.gitignore`).

---

## How to Run

- **Verify the shelf-life formula tests**:
  ```powershell
  python tests.py
  ```
  Prints `ALL TESTS PASSED`.

- **Check live weather and Agmarknet mandi price APIs**:
  ```powershell
  python data_sources.py
  ```
  Prints live weather (or `estimated` fallback if offline/401) and live mandi modal prices per product (or `cached` / `default` fallback).

- **Run the fleet simulator check**:
  ```powershell
  python simulator.py
  ```

- **Launch the ChillGuard dashboard**:
  ```powershell
  streamlit run app.py
  ```

---

## What Is Simulated vs. Live

| Component | Source | Details |
| :--- | :--- | :--- |
| **Vehicle GPS positions** | **Simulated** (`simulator.py`) | Straight-line interpolation across preset Karnataka/South India corridors, formatted as `{timestamp, vehicle_id, lat, lon}`. |
| **Cargo logger temperatures** | **Simulated** (`simulator.py`) | Reefer setpoint + noise, +5 °C door-open spikes, exponential drift toward ambient temp on cooler fault (`tau = 2h`), and ~10% random missing packets forward-filled by `engine.py`, formatted as `{timestamp, lot_id, temp_c, source}`. |
| **Outside weather & forecasts** | **Live API** (`data_sources.py`) | OpenWeatherMap current + 3-hour forecast for origin/destination cities only (cached 10 min, 8s timeout, `30 °C` `estimated` fallback). |
| **Produce market prices** | **Live API** (`data_sources.py`) | `data.gov.in` Agmarknet median `modal_price / 100` for the latest `arrival_date` (cached 1 hour in `cache/prices.json`, falls back to all-India -> cache -> `products.csv` defaults). |
| **200-lot policy evaluation** | **Simulated** (`engine.py`) | Fixed-seed (`2026`) synthetic benchmark comparing *Policy A (Always Continue)* vs *Policy B (Follow ChillGuard)* with Brier score and risk calibration buckets. |

---

## Decision & Safety Rules

- **Fixed Q10=2 Shelf-Life Formula** (`engine.py`):
  - `rate_multiplier = 2 ** ((T - ref_temp_c) / 10)`
  - `consumed_step = (dt_hours / ref_shelf_life_hours) * rate_multiplier`
  - `remaining = max(0, 1 - sum(consumed_step))`
- **5% Safety Filter**: Before comparing costs across *Continue*, *Reroute*, *Sell early (15% / 30%)*, *Move to cold storage* (available at >=20% progress), and *Escalate maintenance* (available on cooler fault), ChillGuard removes every option above **5% spoilage risk**. If every option exceeds 5%, it picks the lowest-risk option and raises a red **`NEEDS HUMAN REVIEW`** alert.

---

## Roadmap

1. **Real temperature loggers**: Connect BLE/cellular temperature probes directly to the existing reading schema `{timestamp, lot_id, temp_c, source}`.
2. **Real GPS trackers**: Ingest truck telematics webhooks into the existing position schema `{timestamp, vehicle_id, lat, lon}`.
3. **Local shelf-life calibration**: Compare arrival quality inspection outcomes against Q10=2 predictions to tune `ref_shelf_life_hours` and `ref_temp_c` in `products.csv` by region and cultivar.
