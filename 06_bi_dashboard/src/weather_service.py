"""Live 7-Day Bangkok Open-Meteo Weather Forecast with Offline Climatology Fallback."""

from __future__ import annotations

from datetime import date
import json
import math
from typing import Any
import urllib.request

import pandas as pd
import streamlit as st

OPEN_METEO_BKK_URL = (
    "https://api.open-meteo.com/v1/forecast"
    "?latitude=13.7563&longitude=100.5018"
    "&hourly=precipitation,temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code"
    "&timezone=Asia%2FBangkok&forecast_days=7"
)


def wmo_code_to_thai(code: int) -> str:
    """Convert WMO weather code into concise Thai description."""
    c = int(code)
    if c == 0:
        return "ท้องฟ้าแจ่มใส"
    if c in (1, 2, 3):
        return "มีเมฆบางส่วน / เมฆมาก"
    if c in (45, 48):
        return "มีหมอก"
    if c in (51, 53, 55, 56, 57):
        return "ฝนปรอย"
    if c in (61, 63, 65, 66, 67):
        return "ฝนตก"
    if c in (80, 81, 82):
        return "ฝนฟ้าคะนอง"
    if c in (95, 96, 99):
        return "พายุฝนฟ้าคะนอง"
    return "สภาพอากาศแปรปรวน"


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_bkk_open_meteo_7d() -> tuple[pd.DataFrame, str]:
    """Fetch 7-day hourly Bangkok weather from Open-Meteo with clean offline fallback."""
    try:
        req = urllib.request.Request(
            OPEN_METEO_BKK_URL,
            headers={"User-Agent": "BKK-Pulse-Dashboard/1.0"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        hourly = payload.get("hourly", {})
        times = hourly.get("time", [])
        if not times:
            return pd.DataFrame(), "offline"
        df = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(times),
                "rain_mm": pd.Series(pd.to_numeric(hourly.get("precipitation", []), errors="coerce")).fillna(0.0).to_numpy(),
                "temp_c": pd.Series(pd.to_numeric(hourly.get("temperature_2m", []), errors="coerce")).fillna(28.0).to_numpy(),
                "humidity_pct": pd.Series(pd.to_numeric(hourly.get("relative_humidity_2m", []), errors="coerce")).fillna(78.0).to_numpy(),
                "wind_speed_kmh": pd.Series(pd.to_numeric(hourly.get("wind_speed_10m", []), errors="coerce")).fillna(8.0).to_numpy(),
                "weather_code": pd.Series(pd.to_numeric(hourly.get("weather_code", []), errors="coerce")).fillna(0).astype(int).to_numpy(),
            }
        ).sort_values("timestamp").reset_index(drop=True)
        df["rain_roll3h"] = df["rain_mm"].rolling(3, min_periods=1).sum()
        df["weather_label_th"] = df["weather_code"].apply(wmo_code_to_thai)
        return df, "live_open_meteo"
    except Exception:
        return pd.DataFrame(), "offline"


def _diurnal_climatology(target_dt: pd.Timestamp) -> dict[str, Any]:
    hr = int(target_dt.hour) + float(target_dt.minute) / 60.0
    temp_c = 28.0 + 3.5 * math.sin(2.0 * math.pi * (hr - 9.0) / 24.0)
    return {
        "rain_mm": 0.0,
        "rain_roll3h": 0.0,
        "temp_c": round(float(temp_c), 1),
        "humidity_pct": 75.0,
        "wind_speed_kmh": 8.0,
        "weather_code": 1,
        "weather_label_th": "สภาพอากาศปกติ (ค่าเฉลี่ย กทม.)",
        "source": "climatology_default",
    }


def get_weather_for_datetime(target_dt: pd.Timestamp, forecast_df: pd.DataFrame) -> dict[str, Any]:
    """Return hourly Open-Meteo weather matching `target_dt` if available, else Bangkok climatology."""
    ts = pd.Timestamp(target_dt).floor("h")
    if forecast_df is not None and not forecast_df.empty:
        hit = forecast_df[forecast_df["timestamp"] == ts]
        if not hit.empty:
            r = hit.iloc[0]
            return {
                "rain_mm": float(r["rain_mm"]),
                "rain_roll3h": float(r["rain_roll3h"]),
                "temp_c": float(r["temp_c"]),
                "humidity_pct": float(r["humidity_pct"]),
                "wind_speed_kmh": float(r["wind_speed_kmh"]),
                "weather_code": int(r["weather_code"]),
                "weather_label_th": str(r["weather_label_th"]),
                "source": "live_open_meteo",
            }
    return _diurnal_climatology(pd.Timestamp(target_dt))


def get_day_hourly_weather(target_date: date, forecast_df: pd.DataFrame) -> dict[int, dict[str, Any]]:
    """Return hourly weather dictionary for hours 6..21 on `target_date`."""
    out: dict[int, dict[str, Any]] = {}
    base = pd.Timestamp(target_date)
    for hr in range(6, 22):
        out[hr] = get_weather_for_datetime(base + pd.Timedelta(hours=hr), forecast_df)
    return out
