"""Fetch real hourly marine + weather data for Petten aan Zee from Open-Meteo (free, no key).

Marine (waves/swell) comes from the Marine API archive; wind from the Historical Weather API.
Output: data/petten_hourly.json, one record per hour.
"""
import json
import os
from datetime import date, timedelta

import requests

LAT, LON = 52.77, 4.66          # Petten aan Zee beach
DAYS_BACK = 60
OUT = os.path.join(os.path.dirname(__file__), "petten_hourly.json")

MARINE_HOURLY = (
    "wave_height,wave_period,wave_direction,"
    "swell_wave_height,swell_wave_period,swell_wave_direction,"
    "wind_wave_height,wind_wave_period,wind_wave_direction,"
    "sea_surface_temperature"
)
WEATHER_HOURLY = "wind_speed_10m,wind_direction_10m,wind_gusts_10m,precipitation,weather_code"

def fetch(url, params):
    params = {**params, "latitude": LAT, "longitude": LON, "wind_speed_unit": "ms", "timezone": "Europe/Amsterdam"}
    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    return r.json()["hourly"]

def main():
    end = date.today()
    start = end - timedelta(days=DAYS_BACK)
    marine = fetch(
        "https://archive-api.open-meteo.com/v1/archive",
        {"start_date": start.isoformat(), "end_date": end.isoformat(), "hourly": MARINE_HOURLY},
    )
    weather = fetch(
        "https://archive-api.open-meteo.com/v1/archive",
        {"start_date": start.isoformat(), "end_date": end.isoformat(), "hourly": WEATHER_HOURLY},
    )
    rows = []
    for i, t in enumerate(marine["time"]):
        row = {"time": t}
        for k, v in marine.items():
            if k != "time":
                row[k] = v[i]
        for k, v in weather.items():
            if k != "time":
                row["wx_" + k] = v[i]
        rows.append(row)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print(f"wrote {OUT} ({len(rows)} hourly records, {start} .. {end})")

if __name__ == "__main__":
    main()
