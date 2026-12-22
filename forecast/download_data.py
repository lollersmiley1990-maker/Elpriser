#!/usr/bin/env python3
"""Step 1 of the price forecast: download the training data and check it.

Downloads
  1. DK1 day-ahead prices (Energinet, free) as one hourly table.
  2. Past weather FORECASTS from Open-Meteo's Previous Runs API (free, no key): for every
     hour, the forecast that was issued 1, 2 ... 7 days earlier. Training on these (and not
     on what the weather actually was) makes the model learn how good a week-old forecast is.

Run:    pip install requests pandas
        python download_data.py                 (first run takes a few minutes)
        python download_data.py --check         (only re-print the summary of saved files)
Output: forecast/data/prices_dk1.csv, forecast/data/weather_prevruns.csv
Safe to interrupt and run again: finished chunks are kept in data/raw/.
Please paste the printed summary back into the chat.
"""
import argparse
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
DATA, RAW = HERE / "data", HERE / "data" / "raw"
EDS = "https://api.energidataservice.dk/dataset/"
PREVIOUS_RUNS = "https://previous-runs-api.open-meteo.com/v1/forecast"

# Places that matter for DK1. Group "a" was downloaded first; group "b" adds the neighbouring markets.
# (name: latitude, longitude, group)
LOCATIONS = {
    "horns_rev":    (55.50, 7.90, "a"),    # North Sea offshore wind
    "thisted":      (56.95, 8.70, "a"),    # north-west Jutland, onshore wind
    "aalborg":      (57.05, 9.92, "a"),    # north Jutland
    "aarhus":       (56.15, 10.20, "a"),   # east Jutland, demand
    "kolding":      (55.50, 9.47, "a"),    # south Jutland
    "hamburg":      (53.55, 9.99, "a"),    # northern Germany (DK1 is tied to the German market)
    "german_bight": (54.20, 7.00, "b"),    # German offshore wind
    "lower_saxony": (52.80, 9.00, "b"),    # German onshore wind and solar
    "netherlands":  (52.60, 4.60, "b"),    # Dutch coast, offshore wind
    "norway_south": (59.20, 7.50, "b"),    # Norwegian hydro region (temperature, demand)
    "sweden_south": (56.60, 13.20, "b"),   # southern Sweden (SE4)
}
VARIABLES = ["temperature_2m", "wind_speed_10m", "wind_speed_80m", "wind_speed_120m",
             "shortwave_radiation", "cloud_cover"]
LEADS = range(1, 8)


# ----------------------------------------------------------------------------- helpers
def get(url, params, tries=6):
    """GET with patience: waits on rate limits (429) and retries temporary server errors."""
    for attempt in range(tries):
        try:
            r = requests.get(url, params=params, timeout=120)
        except requests.RequestException as e:
            print(f"  (network problem: {e}; retrying in 10 s)")
            time.sleep(10)
            continue
        if r.status_code == 429:
            wait = int(r.headers.get("Retry-After", 65))
            print(f"  (rate limit reached, waiting {wait} s ...)")
            time.sleep(wait)
            continue
        if r.status_code >= 500:
            print(f"  (server error {r.status_code}; retrying in 20 s)")
            time.sleep(20)
            continue
        return r
    raise SystemExit("Giving up after repeated failures. Run the script again later (it resumes).")


def chunks(start, end, months):
    """Split [start, end) into pieces of about `months` months."""
    out, a = [], start
    while a < end:
        y, m = a.year + (a.month - 1 + months) // 12, (a.month - 1 + months) % 12 + 1
        b = min(date(y, m, 1), end)
        out.append((a, b))
        a = b
    return out


def cached_json(name, fetch, cache_ok=True):
    path = RAW / name
    if cache_ok and path.exists():
        return json.loads(path.read_text())
    obj = fetch()
    if cache_ok:
        RAW.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj))
    return obj


# ----------------------------------------------------------------------------- prices
def eds_records(dataset, time_col, columns, a, b):
    params = {
        "start": f"{a}T00:00", "end": f"{b}T00:00", "limit": 0,
        "filter": json.dumps({"PriceArea": ["DK1"]}),
        "sort": f"{time_col} asc", "columns": ",".join(columns),
    }
    r = get(EDS + dataset, params)
    if r.status_code != 200:
        raise RuntimeError(f"{dataset}: HTTP {r.status_code} {r.text[:200]}")
    return r.json().get("records", [])


def download_prices(start, today):
    print("\n== Prices (DK1) ==")
    # Where does the 15-minute dataset begin? Everything before that comes from the older hourly dataset.
    probe = get(EDS + "DayAheadPrices", {"limit": 1, "sort": "TimeUTC asc", "filter": json.dumps({"PriceArea": ["DK1"]}),
                                       "columns": "TimeDK"}).json().get("records", [])
    if not probe:
        raise SystemExit("DayAheadPrices returned no records.")
    cutover = max(start, pd.Timestamp(probe[0]["TimeDK"]).date())
    print(f"DayAheadPrices starts {probe[0]['TimeDK'][:10]}; older prices come from Elspotprices.")

    frames = []
    if start < cutover:
        for a, b in chunks(start, cutover, 12):
            print(f"  Elspotprices {a} -> {b}")
            recs = cached_json(f"elspot_{a}_{b}.json",
                               lambda a=a, b=b: eds_records("Elspotprices", "HourUTC",
                                                           ["HourUTC", "SpotPriceDKK", "SpotPriceEUR"], a, b))
            if recs:
                d = pd.DataFrame(recs)
                frames.append(pd.DataFrame({"time_utc": pd.to_datetime(d["HourUTC"], utc=True),
                                            "dkk_mwh": d["SpotPriceDKK"].astype(float),
                                            "eur_mwh": d["SpotPriceEUR"].astype(float), "n_obs": 1}))
    for a, b in chunks(cutover, today + timedelta(days=2), 3):
        print(f"  DayAheadPrices {a} -> {b}")
        recs = cached_json(f"dayahead_{a}_{b}.json",
                           lambda a=a, b=b: eds_records("DayAheadPrices", "TimeUTC",
                                                       ["TimeUTC", "DayAheadPriceDKK", "DayAheadPriceEUR"], a, b),
                           cache_ok=(b <= today))
        if recs:
            d = pd.DataFrame(recs)
            d["hour"] = pd.to_datetime(d["TimeUTC"], utc=True).dt.floor("60min")
            g = d.groupby("hour").agg(dkk_mwh=("DayAheadPriceDKK", "mean"), eur_mwh=("DayAheadPriceEUR", "mean"),
                                      n_obs=("DayAheadPriceDKK", "size")).reset_index().rename(columns={"hour": "time_utc"})
            frames.append(g)
    if not frames:
        raise SystemExit("No price data downloaded.")
    prices = pd.concat(frames).drop_duplicates("time_utc", keep="last").sort_values("time_utc").reset_index(drop=True)
    DATA.mkdir(parents=True, exist_ok=True)
    prices.to_csv(DATA / "prices_dk1.csv", index=False)
    print(f"Saved {len(prices)} hourly prices to {DATA / 'prices_dk1.csv'}")


# ----------------------------------------------------------------------------- weather
def weather_params(variables, a, b, locs):  # locs: list of names
    names = [f"{v}_previous_day{k}" for v in variables for k in LEADS]
    return {
        "latitude": ",".join(str(LOCATIONS[l][0]) for l in locs),
        "longitude": ",".join(str(LOCATIONS[l][1]) for l in locs),
        "start_date": str(a), "end_date": str(b - timedelta(days=1)),
        "hourly": ",".join(names), "timezone": "UTC", "wind_speed_unit": "ms",
    }


def supported_variables():
    """Ask the API which variables it really offers as 'previous day' forecasts."""
    ok = []
    first = next(iter(LOCATIONS))
    for v in VARIABLES:
        r = get(PREVIOUS_RUNS, weather_params([v], date(2024, 6, 1), date(2024, 6, 3), [first]))
        good = False
        if r.status_code == 200:
            j = r.json()
            j = j[0] if isinstance(j, list) else j
            good = "hourly" in j
        print(f"  {v:22s} {'available' if good else 'NOT available (skipped)'}")
        if good:
            ok.append(v)
    return ok


def download_weather(start, today):
    print("\n== Weather forecasts (Open-Meteo Previous Runs) ==")
    variables = supported_variables()
    if not variables:
        raise SystemExit("No weather variables available - tell me this message.")
    frames = []
    for group in sorted({v[2] for v in LOCATIONS.values()}):
        locs = [n for n, v in LOCATIONS.items() if v[2] == group]
        print(f"\n  location group '{group}': {', '.join(locs)}")
        for a, b in chunks(start, today, 3):
            print(f"  {a} -> {b}")

            def fetch(a=a, b=b, locs=locs):
                r = get(PREVIOUS_RUNS, weather_params(variables, a, b, locs))
                if r.status_code != 200:
                    raise RuntimeError(f"Open-Meteo: HTTP {r.status_code} {r.text[:300]}")
                return r.json()

            # group "a" keeps its original file names, so earlier downloads are reused
            fname = f"weather_{a}_{b}.json" if group == "a" else f"weather{group}_{a}_{b}.json"
            resp = cached_json(fname, fetch, cache_ok=(b < today))
            resp = resp if isinstance(resp, list) else [resp]
            for loc, item in zip(locs, resp):
                d = pd.DataFrame(item["hourly"]).rename(columns={"time": "time_utc"})
                d["time_utc"] = pd.to_datetime(d["time_utc"], utc=True)
                d = d.rename(columns={c: c.replace("_previous_day", "_d") for c in d.columns})
                d.insert(1, "location", loc)
                frames.append(d)
            time.sleep(3)
    w = pd.concat(frames).sort_values(["location", "time_utc"]).reset_index(drop=True)
    w.to_csv(DATA / "weather_prevruns.csv", index=False)
    print(f"Saved {len(w)} rows to {DATA / 'weather_prevruns.csv'}")


# ----------------------------------------------------------------------------- summary
def summary():
    print("\n" + "=" * 70 + "\nSUMMARY (please paste everything from here)\n" + "=" * 70)
    p_path, w_path = DATA / "prices_dk1.csv", DATA / "weather_prevruns.csv"
    if p_path.exists():
        p = pd.read_csv(p_path, parse_dates=["time_utc"])
        full = pd.date_range(p["time_utc"].min(), p["time_utc"].max(), freq="60min")
        missing = full.difference(p["time_utc"])
        print(f"\nPRICES  rows={len(p)}  {p['time_utc'].min()} -> {p['time_utc'].max()}")
        print(f"  missing hours: {len(missing)}", ("e.g. " + ", ".join(str(m)[:16] for m in missing[:5])) if len(missing) else "")
        print(f"  hours built from fewer than 4 quarter-hours (15-min era): {int(((p['n_obs'] > 1) & (p['n_obs'] < 4)).sum())}")
        print(f"  DKK/MWh  min {p['dkk_mwh'].min():.0f}  mean {p['dkk_mwh'].mean():.0f}  max {p['dkk_mwh'].max():.0f};"
              f"  negative hours: {int((p['dkk_mwh'] < 0).sum())}")
        by = p.groupby(p["time_utc"].dt.year)["dkk_mwh"].agg(["count", "mean"]).round(0)
        print("  per year (hours, mean DKK/MWh):", {int(y): (int(r['count']), int(r['mean'])) for y, r in by.iterrows()})
    else:
        print("\nPRICES: file not found")
    if w_path.exists():
        w = pd.read_csv(w_path, parse_dates=["time_utc"])
        cols = [c for c in w.columns if c not in ("time_utc", "location")]
        print(f"\nWEATHER rows={len(w)}  locations={w['location'].nunique()}  {w['time_utc'].min()} -> {w['time_utc'].max()}")
        print(f"  columns: {len(cols)} (e.g. {cols[0]}, {cols[-1]})")
        share = w[cols].isna().mean()
        print(f"  share of missing values: overall {share.mean():.1%}; worst column {share.idxmax()} {share.max():.1%}")
        for v in sorted({c.rsplit('_d', 1)[0] for c in cols}):
            if f"{v}_d1" in w and f"{v}_d7" in w:
                cs = {l: g[f"{v}_d1"].corr(g[f"{v}_d7"]) for l, g in w.groupby("location")}
                print(f"  {v:20s} correlation of the 1-day and 7-day forecast: " +
                      ", ".join(f"{l} {c:.2f}" for l, c in cs.items()))
    else:
        print("\nWEATHER: file not found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only summarise the saved files")
    ap.add_argument("--price-start", default="2022-01-01")
    ap.add_argument("--weather-start", default="2024-01-01", help="Previous Runs data begins in 2024")
    ap.add_argument("--skip-weather", action="store_true")
    ap.add_argument("--skip-prices", action="store_true")
    args = ap.parse_args()
    today = date.today()
    if not args.check:
        if not args.skip_prices:
            download_prices(date.fromisoformat(args.price_start), today)
        if not args.skip_weather:
            download_weather(date.fromisoformat(args.weather_start), today)
    summary()


if __name__ == "__main__":
    main()
