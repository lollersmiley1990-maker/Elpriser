"""EV charging prices for Denmark.

Day-ahead spot prices (Energinet / Nord Pool) plus supplier add-on, grid transport
and state taxes, with a finder for the cheapest charging window.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import time as dtime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

TZ = "Europe/Copenhagen"
SLOT = pd.Timedelta(minutes=15)
EDS_URL = "https://api.energidataservice.dk/dataset/DayAheadPrices"
DATAHUB_URL = "https://api.energidataservice.dk/dataset/DatahubPricelist"
DINEL_GLN = "5790000610099"      # DinEl A/S (grid company, AURA's area)
ENERGINET_GLN = "5790000432752"  # Energinet: transmission tariff, system tariff, electricity tax
GRID_CODE = "TCL<100_02"         # "Nettarif C time"
NATIONAL_CODES = ["40000", "41000", "EA-001"]
BAND_NAMES = ["low", "high", "peak"]
BLUE, DARK = "#1473e6", "#1c1f22"

st.set_page_config(page_title="Charging prices – Denmark", page_icon="⚡", layout="wide")

def _detect_mobile() -> bool:
    """Phone layout: ?layout=phone (or ?layout=desktop) in the address wins, otherwise the browser's user agent decides."""
    try:
        q = st.query_params.get("layout")
        if q in ("phone", "mobile"):
            return True
        if q in ("desktop", "wide"):
            return False
    except Exception:  # noqa: BLE001
        pass
    try:
        ua = st.context.headers.get("User-Agent", "") or ""
        return ("Mobi" in ua) or ("iPhone" in ua)
    except Exception:  # noqa: BLE001
        return False


MOBILE = _detect_mobile()

BASE_CSS = (
    ".cg{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px;margin:.3rem 0 .8rem}"
    ".cg div{border:1px solid rgba(128,128,128,.35);border-radius:8px;padding:8px 12px}"
    ".cg small{display:block;opacity:.7;line-height:1.3}"
    ".cg b{display:block;font-size:1.35rem;line-height:1.3}"
    "@media (max-width:640px){"
    ".block-container,[data-testid='stMainBlockContainer']{padding:4.2rem .7rem 3rem !important}"
    "h1{font-size:1.6rem !important}h2,h3{font-size:1.25rem !important}"
    "[data-testid='stMetricValue']{font-size:1.5rem}"
    ".tg div{padding:9px 10px;font-size:.95rem}"
    ".cg b{font-size:1.2rem}}"
)
st.markdown(f"<style>{BASE_CSS}</style>", unsafe_allow_html=True)


def plot(fig):
    """Show a Plotly chart. On a phone the chart must not capture swipes (so the page still scrolls) and the toolbar is hidden."""
    if MOBILE:
        fig.update_layout(dragmode=False)
        fig.update_xaxes(fixedrange=True)
        fig.update_yaxes(fixedrange=True)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    else:
        st.plotly_chart(fig, width="stretch")


def cards(items):
    """Summary boxes that sit side by side on a wide screen and wrap to two per row on a phone.
    items: list of (label, value, caption)."""
    html = '<div class="cg">' + "".join(
        f"<div><small>{lab}</small><b>{val}</b><small>{cap}</small></div>" for lab, val, cap in items) + "</div>"
    st.markdown(html, unsafe_allow_html=True)


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "forecast"))
try:  # the week-ahead view needs scikit-learn; the rest of the app works without it
    import importlib

    import fcore

    # A running app keeps imported modules in memory. Reload fcore.py whenever the file has changed on disk,
    # so a new version takes effect without having to reboot the app.
    _fc_mtime = (HERE / "forecast" / "fcore.py").stat().st_mtime
    if getattr(fcore, "_app_mtime", None) != _fc_mtime:
        fcore = importlib.reload(fcore)
        fcore._app_mtime = _fc_mtime
except Exception as _e:  # noqa: BLE001
    fcore, _fcore_error = None, str(_e)
MODEL_PATH = HERE / "forecast" / "model.joblib"
OPEN_METEO = "https://api.open-meteo.com/v1/forecast"


def kr(x: float) -> str:
    return f"{x:.2f}".replace(".", ",")


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def _from_eds() -> pd.DataFrame:
    """Energinet's Energi Data Service: today and tomorrow, DK1 + DK2, per quarter hour."""
    params = {
        "start": "StartOfDay",
        "end": "StartOfDay",
        "endOffset": "P2D",
        "sort": "TimeUTC",
        "limit": 0,
        "filter": json.dumps({"PriceArea": ["DK1", "DK2"]}),
    }
    r = requests.get(EDS_URL, params=params, timeout=20)
    r.raise_for_status()
    rows = r.json().get("records", [])
    if not rows:
        raise ValueError("no records returned")
    df = pd.DataFrame(rows)
    df = df[df["DayAheadPriceDKK"].notna()]
    return pd.DataFrame(
        {
            "area": df["PriceArea"],
            "start": pd.to_datetime(df["TimeUTC"], utc=True),
            "mwh": df["DayAheadPriceDKK"].astype(float),
        }
    )


def _from_elp() -> pd.DataFrame:
    """Backup source: elprisenligenu.dk (one file per day and area)."""
    now = pd.Timestamp.now(tz=TZ)
    rows = []
    for offset in (0, 1):
        day = now + pd.Timedelta(days=offset)
        for area in ("DK1", "DK2"):
            url = f"https://www.elprisenligenu.dk/api/v1/prices/{day:%Y}/{day:%m-%d}_{area}.json"
            r = requests.get(url, timeout=20)
            if r.status_code == 404:  # tomorrow not published yet
                continue
            r.raise_for_status()
            for x in r.json():
                rows.append(
                    {
                        "area": area,
                        "start": pd.to_datetime(x["time_start"], utc=True),
                        "mwh": float(x["DKK_per_kWh"]) * 1000,
                    }
                )
    if not rows:
        raise ValueError("no records returned")
    return pd.DataFrame(rows)


@st.cache_data(ttl=600, show_spinner="Loading prices…")
def load_prices():
    errors = []
    for name, fn in (("Energi Data Service", _from_eds), ("elprisenligenu.dk", _from_elp)):
        try:
            df = fn()
            df = df.sort_values(["area", "start"]).reset_index(drop=True)
            return df, name, pd.Timestamp.now(tz=TZ), errors
        except Exception as e:  # noqa: BLE001 - we want to show any failure
            errors.append(f"{name} failed ({e})")
    raise RuntimeError(" → ".join(errors))


@st.cache_resource
def _tariff_store():
    return {"t": 0.0, "data": None, "err": None, "err_t": 0.0}


def load_tariffs():
    """Grid tariff (DinEl) and national charges from Energinet's DatahubPricelist.

    One small request, kept for 24 hours. A failure is remembered for 5 minutes so the
    service is not hammered. Returns (records or None, error text or None).
    """
    store, now = _tariff_store(), time.time()
    if store["data"] is not None and now - store["t"] < 86400:
        return store["data"], None
    if store["err"] and now - store["err_t"] < 300:
        return store["data"], store["err"]
    try:
        params = {
            "limit": 0,
            "filter": json.dumps({"GLN_Number": [DINEL_GLN, ENERGINET_GLN],
                                  "ChargeTypeCode": [GRID_CODE] + NATIONAL_CODES}),
        }
        r = requests.get(DATAHUB_URL, params=params, timeout=30)
        r.raise_for_status()
        recs = []
        for x in r.json().get("records", []):
            p = [x.get(f"Price{i}") for i in range(1, 25)]
            if p[0] is None:
                continue
            p = [float(v) if v is not None else float(p[0]) for v in p]  # flat rates only fill Price1
            recs.append({
                "code": x["ChargeTypeCode"],
                "from": pd.Timestamp(x["ValidFrom"]),
                "to": pd.Timestamp(x["ValidTo"]) if x.get("ValidTo") else pd.Timestamp.max,
                "prices": p,
            })
        if not any(x["code"] == GRID_CODE for x in recs):
            raise ValueError("no grid tariff records found")
        store.update(t=now, data=recs, err=None)
        return recs, None
    except Exception as e:  # noqa: BLE001
        store.update(err=str(e), err_t=now)
        return store["data"], store["err"]


def live_rates(recs, date):
    """Hourly grid tariff and state charges for one date, kr/kWh with VAT (or None if unpublished)."""
    ts = pd.Timestamp(date)

    def pick(code):
        c = [x for x in recs if x["code"] == code and x["from"] <= ts < x["to"]]
        return max(c, key=lambda x: x["from"]) if c else None

    grid, nat = pick(GRID_CODE), [pick(c) for c in NATIONAL_CODES]
    if grid is None or any(n is None for n in nat):
        return None
    return {
        "grid": np.array(grid["prices"]) * 1.25,
        "state": sum(np.array(n["prices"]) for n in nat) * 1.25,
    }


# ----------------------------------------------------------------------------
# Price model
# ----------------------------------------------------------------------------
def add_prices(df: pd.DataFrame, s: dict, recs=None) -> pd.DataFrame:
    """Add electricity part, tariff part and total (kr/kWh, all with VAT)."""
    d = df.copy()
    d["start"] = d["start"].dt.tz_convert(TZ)
    d["end"] = d["start"] + SLOT
    hour, month = d["start"].dt.hour.to_numpy(), d["start"].dt.month.to_numpy()
    winter = (month >= 10) | (month <= 3)
    band = np.where(hour < 6, 0, np.where((hour >= 17) & (hour < 21), 2, 1))
    rates = {True: s["winter"], False: s["summer"]}
    grid = np.array([rates[bool(w)][b] for w, b in zip(winter, band)])
    d["band"] = band
    d["elec"] = d["mwh"] / 1000 * 1.25 + s["addon"] / 100  # spot with VAT + add-on (VAT incl.)
    tariff = (grid + s["state"]) / 100 if s["total"] else np.zeros(len(d))
    live = np.zeros(len(d), dtype=bool)
    if s["total"] and recs:  # replace the typed rates with Energinet's wherever they are published
        dates = d["start"].dt.tz_localize(None).dt.normalize().to_numpy()
        cache = {}
        for i, (dt_, h) in enumerate(zip(dates, hour)):
            if dt_ not in cache:
                cache[dt_] = live_rates(recs, dt_)
            lr = cache[dt_]
            if lr is not None:
                tariff[i] = lr["grid"][h] + lr["state"][h]
                live[i] = True
    d["tariff"] = tariff
    d["live"] = live
    d["price"] = d["elec"] + d["tariff"]
    return d


def find_window(d: pd.DataFrame, hours: int, now: pd.Timestamp, deadline, slot=SLOT):
    n = int(round(pd.Timedelta(hours=hours) / slot))
    if len(d) < n:
        return None
    starts, ends = list(d["start"]), list(d["end"])
    csum = np.concatenate([[0.0], np.cumsum(d["price"].to_numpy())])
    best = None
    for i in range(len(d) - n + 1):
        j = i + n - 1
        if ends[i] <= now:
            continue
        if starts[j] - starts[i] != (n - 1) * slot:
            continue
        if deadline is not None and ends[j] > deadline:
            continue
        avg = (csum[i + n] - csum[i]) / n
        if best is None or avg < best["avg"] - 1e-9:
            best = {"i": i, "n": n, "avg": avg, "start": starts[i], "end": ends[j]}
    return best


def add_day_labels(fig, x_start, x_end, label):
    """Day dividers, and each day's name centred above its part of the chart."""
    for date in sorted({t.date() for t in pd.date_range(x_start.normalize(), x_end, freq="D")}):
        midnight = pd.Timestamp(date)
        if midnight > x_start:
            fig.add_shape(type="line", x0=midnight, x1=midnight, xref="x", y0=0, y1=1, yref="paper",
                          line=dict(color="#c4ccd0", width=1))
        a, b = max(midnight, x_start), min(midnight + pd.Timedelta(days=1), x_end)
        if b > a:
            fig.add_annotation(x=a + (b - a) / 2, y=1, xref="x", yref="paper", yshift=6, text=f"<b>{label(date)}</b>",
                               showarrow=False, xanchor="center", yanchor="bottom")


def to_hourly(d: pd.DataFrame) -> pd.DataFrame:
    """Hourly prices as the plain average of the four quarter-hour prices. The tariffs are constant
    within an hour and VAT is a fixed factor, so averaging the total price equals taking the
    average spot price and adding the tariffs."""
    hour = d["start"].dt.tz_convert("UTC").dt.floor("60min").dt.tz_convert(TZ)
    out = (d.assign(hour=hour).groupby("hour", sort=True)
           .agg(price=("price", "mean"), elec=("elec", "mean"), tariff=("tariff", "mean"), mwh=("mwh", "mean"),
                band=("band", "first"), live=("live", "all")).reset_index().rename(columns={"hour": "start"}))
    out["end"] = out["start"] + pd.Timedelta(hours=1)
    return out


def time_span(start, end, hourly: bool) -> str:
    return f"{start:%H}–{end:%H}" if hourly else f"{start:%H:%M}–{end:%H:%M}"


def price_color(v: float, lo: float, hi: float) -> str:
    """Cell colour: green for cheap, amber in the middle, red for expensive (works on light and dark pages)."""
    t = 0.5 if hi <= lo else (v - lo) / (hi - lo)
    cheap, mid, high = (15, 143, 116), (223, 174, 47), (201, 74, 48)
    a, b, u = (cheap, mid, t * 2) if t < 0.5 else (mid, high, (t - 0.5) * 2)
    r, g, bl = (round(a[i] + (b[i] - a[i]) * u) for i in range(3))
    return f"background-color: rgba({r},{g},{bl},0.35)"


def price_table(d: pd.DataFrame, slot, now, win=None, total=True, extra=None):
    """Table in the style of stromligning.dk: one row per hour (or quarter), coloured by price."""
    d = d.reset_index(drop=True)
    hourly = slot >= pd.Timedelta(hours=1)
    rows = []
    for r in d.itertuples():
        mark = []
        if r.start <= now < r.end:
            mark.append("now")
        if win is not None and r.start >= win["start"] and r.end <= win["end"]:
            mark.append("★ cheapest")
        row = {"Time": time_span(r.start, r.end, hourly), "kr/kWh": kr(r.price)}
        if total:
            row["Electricity"] = kr(r.elec)
            row["Transport and taxes"] = kr(r.tariff)
            row["Tariff"] = BAND_NAMES[int(r.band)]
        if extra:
            for name, values in extra.items():
                row[name] = values[r.Index]
        row[" "] = " · ".join(mark)
        rows.append(row)
    df = pd.DataFrame(rows)
    css = pd.DataFrame("", index=df.index, columns=df.columns)
    lo, hi = d["price"].min(), d["price"].max()
    for i, p in enumerate(d["price"]):
        css.loc[i, "kr/kWh"] = price_color(p, lo, hi)
    for i in df.index[df[" "].str.contains("now")]:
        css.iloc[i, :] = css.iloc[i, :] + "font-weight: 700;"
    return df.style.apply(lambda _: css, axis=None)


def show_table(styled, n_rows: int):
    st.dataframe(styled, hide_index=True, width="stretch", height=min(38 * (n_rows + 1) + 3, 720))


TILE_CSS = (
    ".tg{display:grid;grid-template-columns:repeat(4,1fr);grid-template-rows:repeat(var(--r),auto);"
    "grid-auto-flow:column;gap:3px;margin-bottom:1.2rem}"
    ".tg div{display:flex;justify-content:space-between;align-items:center;gap:8px;padding:11px 14px;color:#14211d;"
    "font-size:1.02rem;border-left:5px solid transparent;border-radius:2px}"
    ".tg div.now{border-left-color:#0b4ea2}.tg span{white-space:nowrap}"
    "@media (max-width:760px){.tg{grid-template-columns:repeat(2,1fr);grid-template-rows:repeat(var(--r2),auto)}}"
)


def tile_color(t: float) -> str:
    """Green (cheap) through grey-olive to red (expensive)."""
    t = min(max(t, 0.0), 1.0)
    cheap, mid, high = (26, 198, 91), (128, 130, 104), (181, 98, 82)
    a, b, u = (cheap, mid, t * 2) if t < 0.5 else (mid, high, (t - 0.5) * 2)
    return "rgb(%d,%d,%d)" % tuple(round(a[i] + (b[i] - a[i]) * u) for i in range(3))


def show_tiles(d: pd.DataFrame, slot, now, win=None, breakdown=False):
    """One block per day: a grid of coloured tiles with the hour and the total price (like stromligning.dk)."""
    d = d.reset_index(drop=True)
    hourly = slot >= pd.Timedelta(hours=1)
    lo, hi = d["price"].min(), d["price"].max()
    approx = d["approx"].to_numpy() if "approx" in d.columns else np.zeros(len(d), dtype=bool)
    day_of = d["start"].dt.date
    for day in sorted(day_of.unique()):
        cells = []
        for i in d.index[day_of == day]:
            r = d.loc[i]
            t = 0.5 if hi <= lo else (r["price"] - lo) / (hi - lo)
            label = f"{r['start']:%H}" if hourly else f"{r['start']:%H:%M}"
            now_cls = "now" if r["start"] <= now < r["end"] else ""
            star = "★ " if (win is not None and r["start"] >= win["start"] and r["end"] <= win["end"]) else ""
            tip = time_span(r["start"], r["end"], hourly)
            if breakdown:
                tip += f": electricity {kr(r['elec'])} + transport and taxes {kr(r['tariff'])}"
            cells.append(f'<div class="{now_cls}" style="background:{tile_color(t)}" title="{tip}">'
                         f'<b>{star}{label}</b><span>{"~" if approx[i] else ""}{kr(r["price"])} kr</span></div>')
        st.markdown(f"**{day:%A %d %B}**")
        st.markdown(f'<style>{TILE_CSS}</style><div class="tg" style="--r:{-(-len(cells) // 4)};--r2:{-(-len(cells) // 2)}">'
                    + "".join(cells) + "</div>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Week ahead (estimate)
# ----------------------------------------------------------------------------
@st.cache_resource
def _read_model(mtime: float):
    import joblib
    return joblib.load(MODEL_PATH)


def load_bundle():
    """The trained model, or None if the file is missing. A missing file is never cached, and a
    new model file is picked up automatically (the cache key is the file's modification time)."""
    if not MODEL_PATH.exists():
        return None
    return _read_model(MODEL_PATH.stat().st_mtime)


@st.cache_data(ttl=1800, show_spinner="Loading price history…")
def load_history() -> pd.Series:
    """DK1 hourly day-ahead prices (DKK/MWh) for the last 45 days, plus tomorrow if published."""
    today = pd.Timestamp.now(tz=TZ).normalize().tz_localize(None)
    params = {
        "start": str((today - pd.Timedelta(days=45)).date()),
        "end": str((today + pd.Timedelta(days=2)).date()),
        "sort": "TimeUTC", "limit": 0, "columns": "TimeUTC,DayAheadPriceDKK",
        "filter": json.dumps({"PriceArea": ["DK1"]}),
    }
    for _ in range(3):
        r = requests.get(EDS_URL, params=params, timeout=30)
        if r.status_code == 429:
            time.sleep(5)
            continue
        r.raise_for_status()
        break
    else:
        raise RuntimeError("the price service is rate limiting; try again in a minute")
    df = pd.DataFrame(r.json()["records"])
    df = df[df["DayAheadPriceDKK"].notna()]
    hour = pd.to_datetime(df["TimeUTC"], utc=True).dt.floor("60min")
    return df["DayAheadPriceDKK"].astype(float).groupby(hour).mean().sort_index()


@st.cache_data(ttl=3 * 3600, show_spinner="Loading weather forecast…")
def load_weather_now() -> pd.DataFrame:
    """Current Open-Meteo forecast for the weather points the model uses (free, no key)."""
    names = list(fcore.LOCATIONS)
    params = {
        "latitude": ",".join(str(fcore.LOCATIONS[n][0]) for n in names),
        "longitude": ",".join(str(fcore.LOCATIONS[n][1]) for n in names),
        "hourly": ",".join(fcore.VARIABLES), "forecast_days": 9, "past_days": 3,
        "timezone": "UTC", "wind_speed_unit": "ms",
    }
    r = requests.get(OPEN_METEO, params=params, timeout=60)
    r.raise_for_status()
    js = r.json()
    js = js if isinstance(js, list) else [js]
    frames = []
    for name, item in zip(names, js):
        h = item["hourly"]
        d = pd.DataFrame({"time_utc": pd.to_datetime(h["time"], utc=True)})
        for v in fcore.VARIABLES:
            d[f"{v}_d2"] = h[v]      # the model reads the current forecast as its "days ahead" input
        d.insert(1, "location", name)
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


@st.cache_data(ttl=1800, show_spinner="Calculating the forecast…")
def week_forecast(_bundle, _hist, _wx, tick):
    return fcore.forecast_week(_bundle, _hist, _wx)


def conf_label(kind: str, lead: int) -> str:
    return "known" if kind == "known" else "good" if lead <= 3 else "fair" if lead == 4 else "rough"


def week_frame(area, settings, live_mode, total):
    """Prices for the coming days (known tomorrow + forecast), all-in, hour by hour. Shows its own messages and
    returns None if the forecast cannot be made."""
    if fcore is None:
        st.error(f"The forecast code could not be loaded: {_fcore_error}")
        return
    if area != "DK1":
        st.info("The week-ahead forecast is built for DK1 (West Denmark). Choose DK1 in the sidebar.")
        return
    bundle = load_bundle()
    if bundle is None:
        st.info("No forecast model found. Run `train_final.py` and add `forecast/model.joblib` to the repository.")
        return
    if any(c in bundle["feats"] for c in ("m90", "vol7", "trend7_30", "trend30_90", "vol7_rel")) and not hasattr(fcore, "TREND_FEATURES"):
        st.error("This model needs the newer `forecast/fcore.py`. Upload `fcore.py` and `model.joblib` together, from the same training run.")
        return
    try:
        hist, wx = load_history(), load_weather_now()
        res = week_forecast(bundle, hist, wx, int(time.time() // 1800))
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not make the forecast: {e}")
        return

    now = pd.Timestamp.now(tz=TZ)
    today = now.normalize().tz_localize(None)
    fc, last_known = res["forecast"], res["last_known_day"]
    meta = bundle.get("meta", {})
    st.caption(
        f"Estimate from weather forecasts and recent prices. Model trained on data up to {meta.get('trained_until', '?')}. "
        "Reliable for the next 2–3 days, rough further out."
    )
    if res.get("missing_features"):
        st.warning("The model file and `forecast/fcore.py` do not match (missing inputs: "
                   + ", ".join(res["missing_features"][:6]) + "). Upload both files from the same training run.")
    if res["wind_missing"] > 0.2:
        st.warning("Part of the weather forecast is missing, so the estimate is less reliable than usual.")
    if meta.get("trained_until") and (today - pd.Timestamp(meta["trained_until"])).days > 75:
        st.warning("The model is more than 2 months old. Retraining it keeps the estimate sharp.")

    parts = []
    if last_known > today:  # tomorrow's prices are published: use them as they are
        loc = hist.index.tz_convert(TZ).tz_localize(None).normalize()
        k = hist[loc == last_known]
        parts.append(pd.DataFrame({"area": "DK1", "start": k.index, "mwh": k.to_numpy(), "lo": k.to_numpy(),
                                   "hi": k.to_numpy(), "kind": "known", "lead": 1}))
    parts.append(pd.DataFrame({"area": "DK1", "start": fc["time_utc"], "mwh": fc["fc"], "lo": fc["lo"],
                               "hi": fc["hi"], "kind": "estimate", "lead": fc["lead"]}))
    wk = pd.concat(parts, ignore_index=True)
    wk = wk[wk["start"] + SLOT * 4 > now.tz_convert("UTC")]

    recs, tariff_err = (load_tariffs() if (total and live_mode) else (None, None))
    d = add_prices(wk, settings, recs if live_mode else None).reset_index(drop=True)
    addon_kr = settings["addon"] / 100
    d["lo_total"] = d["lo"] / 1000 * 1.25 + addon_kr + d["tariff"]
    d["hi_total"] = d["hi"] / 1000 * 1.25 + addon_kr + d["tariff"]
    d["day"] = d["start"].dt.tz_localize(None).dt.normalize()
    d["conf"] = [conf_label(k, int(ld)) for k, ld in zip(d["kind"], d["lead"])]
    # hourly rows: the model works hourly, so a "slot" here is one hour
    d["end"] = d["start"] + pd.Timedelta(hours=1)

    return {"d": d, "res": res, "now": now, "today": today, "hist": hist, "tariff_err": tariff_err}


def week_view(area, settings, live_mode, total, hours, show_breakdown=False):
    ctx = week_frame(area, settings, live_mode, total)
    if ctx is None:
        return
    d, res, now, today, hist, tariff_err = (ctx[k] for k in ("d", "res", "now", "today", "hist", "tariff_err"))

    daily = d.groupby("day").agg(price=("price", "mean"), kind=("kind", "first"), lead=("lead", "first"),
                                 n=("price", "size")).reset_index()
    daily = daily[daily["n"] >= 20]
    daily["conf"] = [conf_label(k, int(ld)) for k, ld in zip(daily["kind"], daily["lead"])]
    daily["label"] = daily["day"].dt.strftime("%a %d %b")
    cheapest = daily.loc[daily["price"].idxmin()]

    # --- best window over the whole week, and per day
    best = find_window_hourly(d, hours, now)
    items = [("Cheapest day", cheapest["label"], f"{kr(cheapest['price'])} kr/kWh on average ({cheapest['conf']})")]
    if best:
        sub = d.iloc[best["i"]: best["i"] + best["n"]]
        items.append((f"Cheapest {hours}-hour window", f"{best['start']:%a %H:%M} – {best['end']:%H:%M}",
                      f"{kr(best['avg'])} kr/kWh, likely {kr(sub['lo_total'].mean())}–{kr(sub['hi_total'].mean())} ({sub['conf'].iloc[0]})"))
    else:
        items.append((f"Cheapest {hours}-hour window", "–", ""))
    cards(items)

    # --- daily bars
    opacity = {"known": 1.0, "good": 0.85, "fair": 0.6, "rough": 0.4}
    fig = go.Figure(go.Bar(
        x=daily["label"], y=daily["price"], text=[kr(v) for v in daily["price"]], textposition="outside",
        marker=dict(color=BLUE, opacity=[opacity[c] for c in daily["conf"]],
                    line=dict(color=[DARK if lbl == cheapest["label"] else "rgba(0,0,0,0)" for lbl in daily["label"]], width=2)),
        hovertext=[f"{lbl}: {kr(p)} kr/kWh ({c})" for lbl, p, c in zip(daily["label"], daily["price"], daily["conf"])],
        hoverinfo="text"))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white", paper_bgcolor="white",
                      font=dict(color=DARK),
                      title=dict(text="Average price per day (kr/kWh, all included) – fainter bars are less certain; outline = cheapest",
                                 font=dict(size=14)),
                      yaxis=dict(title="kr/kWh", gridcolor="#e3e8e6", rangemode="tozero"))
    plot(fig)

    # --- best window per day
    rows = []
    for day, g in d.groupby("day"):
        g = g.reset_index(drop=True)
        if len(g) < 20:
            continue
        w = find_window_hourly(g, hours, now)
        if not w:
            continue
        s = g.iloc[w["i"]: w["i"] + w["n"]]
        rows.append({"Day": f"{day:%a %d %b}", "Cheapest window": f"{w['start']:%H:%M} – {w['end']:%H:%M}",
                     "Average (kr/kWh)": kr(w["avg"]),
                     "Likely range": f"{kr(s['lo_total'].mean())} – {kr(s['hi_total'].mean())}",
                     "Certainty": s["conf"].iloc[0]})
    st.markdown(f"**Cheapest {hours}-hour window each day**")
    day_table = pd.DataFrame(rows)
    st.dataframe(day_table.drop(columns=["Likely range"]) if MOBILE else day_table, hide_index=True, width="stretch")

    # --- hourly prices: chart or table
    show = st.radio("Show hourly prices as", ["Chart", "Table", "Tiles"], index=2 if MOBILE else 0, horizontal=True, key="week_display")
    if show == "Tiles":
        d["approx"] = d["kind"] == "estimate"
        show_tiles(d, pd.Timedelta(hours=1), now, {"start": best["start"], "end": best["end"]} if best else None,
                   total and show_breakdown)
        st.caption("~ marks an estimate. Colours compare all the days shown. ★ is the cheapest window of the week.")
    elif show == "Table":
        labels = [f"{x:%a %d %b}" for x in sorted(d["day"].unique())]
        pick = st.selectbox("Day", labels)
        dd = d[d["day"].dt.strftime("%a %d %b") == pick].reset_index(drop=True)
        extra = {"Likely range": [f"{kr(a)} – {kr(b)}" for a, b in zip(dd["lo_total"], dd["hi_total"])],
                 "Certainty": list(dd["conf"])}
        win = find_window_hourly(dd, hours, now)
        show_table(price_table(dd, pd.Timedelta(hours=1), now, {"start": win["start"], "end": win["end"]} if win else None,
                               total and show_breakdown, extra), len(dd))
        st.caption("Colours compare the hours within the chosen day. Forecast days are estimates; 'likely range' is where about 80% of outcomes fell in testing.")
    else:
        x = d["start"].dt.tz_localize(None) + pd.Timedelta(minutes=30)
        op = np.array([opacity[c] for c in d["conf"]])
        tips = [f"{r.start:%a %H:%M} – {kr(r.price)} kr/kWh ({r.conf}; likely {kr(r.lo_total)}–{kr(r.hi_total)})" for r in d.itertuples()]
        fig = go.Figure()
        fig.add_scatter(x=x, y=d["lo_total"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=x, y=d["hi_total"], mode="lines", line=dict(width=0), fill="tonexty",
                        fillcolor="rgba(20,115,230,0.15)", name="Likely range (80%)", hoverinfo="skip")
        bw = 3600 * 1000 * 0.9
        if total:
            fig.add_bar(x=x, y=d["tariff"], base=0, width=bw, name="Transport and taxes",
                        marker=dict(color=DARK, opacity=op), hovertext=tips, hoverinfo="text")
        fig.add_bar(x=x, y=d["elec"], base=d["tariff"], width=bw, name="Electricity",
                    marker=dict(color=BLUE, opacity=op), hovertext=tips, hoverinfo="text")
        if best:
            fig.add_vrect(x0=best["start"].tz_localize(None), x1=best["end"].tz_localize(None),
                          fillcolor=DARK, opacity=0.10, line_width=0, layer="below")
        add_day_labels(fig, x.iloc[0] - pd.Timedelta(minutes=30), x.iloc[-1] + pd.Timedelta(minutes=30),
                       lambda day: f"{pd.Timestamp(day):%a %d %b}")
        fig.update_layout(barmode="overlay", height=420, margin=dict(l=10, r=10, t=56, b=10),
                          plot_bgcolor="white", paper_bgcolor="white", font=dict(color=DARK),
                          legend=dict(orientation="h", yanchor="top", y=-0.12, x=0),
                          yaxis=dict(title="kr/kWh", gridcolor="#e3e8e6", zerolinecolor="#9aa5a1"),
                          xaxis=dict(tickformat="%H", dtick=6 * 3600 * 1000, gridcolor="#eef1f0"), hovermode="closest")
        plot(fig)
    if tariff_err and live_mode and total:
        st.caption(f"Could not refresh live tariffs ({tariff_err}). Using the last known or your own values.")
    with st.expander("How reliable is this?"):
        st.markdown(
            "Tested on 2025–2026, standing on each day as if the forecast was new:\n"
            "- The average error on the spot price was about 18 øre/kWh two days ahead and 25 øre/kWh a week ahead "
            "(prices swing about 38 øre around their average).\n"
            "- The model found the cheapest day of the six in 57% of the weeks (guessing gives 17%).\n"
            "- Choosing the cheapest window of the week, instead of only looking at tomorrow's known prices, would have "
            "cost about 11 øre/kWh less if the car can wait 3 days, and about 20 øre/kWh less if it can wait 7 days "
            "(spot price, before VAT).\n"
            "- The hour-by-hour shape from day 4 on is the typical weekly pattern; only the level of each day is forecast.\n"
            "The shaded band is where about 80% of outcomes fell. The 'finished by' setting is not used in this view."
        )


def explain_view():
    bundle = load_bundle() if fcore is not None else None
    meta = (bundle or {}).get("meta", {})
    n_rows = f"{meta['n_rows']:,}".replace(",", ".") if "n_rows" in meta else "about 150.000"
    n_feat = len(bundle["feats"]) if bundle else "about 25"
    upto = meta.get("trained_until", "the most recent download")

    st.subheader("How the week-ahead forecast works")
    st.markdown("##### What data was it trained on?")
    st.markdown(
        f"""
- **Electricity prices:** hourly day-ahead spot prices for DK1 (West Denmark) from Energinet, January 2022 onwards. They give the recent price level and the typical weekly pattern. The model learns from examples starting in 2024.
- **Past weather forecasts:** for 11 places (North Sea offshore wind, Thisted, Aalborg, Aarhus, Kolding, Hamburg, the German Bight, Lower Saxony, the Dutch coast, southern Norway and southern Sweden): temperature, wind at 10, 80 and 120 metres, solar radiation and cloud cover. Each hour is included as it was forecast **1 to 7 days earlier**, from Open-Meteo's archive, so the model learns how reliable an old forecast really is. January to March 2024 is partly missing.
- **Calendar:** hour, weekday, month and Danish public holidays.
- **Size:** {n_rows} training examples (one per target hour and forecast day), {n_feat} input variables, data up to {upto}.
- **Not included:** gas, coal and CO₂ prices, Norwegian and Swedish reservoir levels, power plant outages, the actual wind output, and neighbouring countries' electricity prices. The average price of the last 7 days stands in for most of these.
"""
    )
    st.markdown("##### The same story three ways")
    t5, ths, tme, tcs = st.tabs(["Like I'm 5", "High schooler", "Mechanical engineer", "Computer scientist"])
    with t5:
        st.write(
            "Think of electricity like ice cream on a beach. When lots of it is made, it's cheap, and when there's "
            "hardly any, it costs more. Windmills in Denmark, Germany and the Netherlands make lots of electricity on "
            "windy days, so the price drops. When it's calm, dark and cold and everyone is cooking dinner, there isn't "
            "enough, so the price goes up. We showed a computer almost three years of what the weather forecast said and "
            "what the price turned out to be, hour by hour, and it learned the pattern, a bit like learning that dark "
            "clouds usually mean rain. Each day it looks at the newest weather forecast and the latest prices and guesses "
            "the price for every hour of the next days. Tomorrow's guess is pretty good. A guess for next week is like the "
            "weather forecast for next week: a helpful hint, not a promise. That is why the later days are faded and "
            "have a grey band showing where the price will probably end up."
        )
    with ths:
        st.write(
            "The price of electricity follows supply and demand, just like in economics class. On a windy day the wind "
            "turbines produce a lot of electricity at almost no cost, so supply is high and the price falls. On a calm, "
            "cold winter evening, when everyone gets home and turns on the lights and the oven, demand is high and "
            "supply is tight, so the price rises. DK1 is also connected to Germany, the Netherlands, Norway and Sweden, "
            "so the weather there matters too. To turn this into a forecast we used machine learning: instead of writing "
            f"the rules ourselves, we gave a computer {n_rows} past examples. Each one had the weather forecast that was "
            "available a few days before, the hour and weekday, the recent price level, and the price that actually "
            "followed. The computer built hundreds of small decision trees, which are like chains of yes/no questions such "
            "as 'is it windy in Germany?' and 'is it evening?', and combined their answers into one estimate. To test it "
            "honestly we pretended to be in the past: for each period, the model only got to see data from before it, and "
            "we then compared its guesses with what really happened. Two days ahead it is off by about 18 øre per kWh on "
            "average, and a week ahead by about 25 øre. It is good at telling which day will be cheap, and less good at "
            "single hours, so the grey band shows how far off it might be. It also knows nothing about gas prices or "
            "power plant breakdowns, which can shift prices in ways the weather cannot explain."
        )
    with tme:
        st.write(
            "Think of the spot price as the output of a system that is too complex to model from first principles, but "
            "whose main inputs you can estimate. It is the clearing price of a merit-order stack: nearly free wind and "
            "solar shift the supply curve to the right and push the price down, while cold, calm, dark evenings push "
            "demand up the steep end of the curve. Instead of modelling the stack, we fit an empirical map, a "
            "data-driven look-up table built from many small decision trees, from the boundary conditions (forecast wind "
            "speed offshore and over Jutland, Germany, the Netherlands and Sweden, solar irradiance, temperature, hour, "
            "weekday, holidays) to the price. The price is expressed as a deviation from its 7-day average, which acts "
            "as the operating point and carries everything we cannot measure, such as fuel prices. Errors in the "
            "boundary conditions propagate to the output: a one-day weather forecast is accurate, but a seven-day wind "
            "forecast is only weakly related to what actually happens. So the average price error grows from about 18 "
            "øre/kWh two days ahead to about 25 øre/kWh a week ahead, and the grey band is a tolerance interval, like a "
            "measurement uncertainty, calibrated on the most recent 90 days so that roughly 80% of outcomes fall inside it."
        )
    with tcs:
        st.write(
            f"It is a supervised regression on a panel of (origin day D, target hour, lead k = 2…7) examples, "
            f"{n_rows} rows in total, where each hour appears once per lead. The target is price minus the trailing "
            f"7-day mean known at D+1. The {n_feat} features are: calendar variables, the lead, the price 168 hours "
            "earlier, trailing 7-, 30- and 90-day means, how fast the level has been changing, the size of the recent daily swings, "
            "the 7-day mean for that hour of day, tomorrow's price for that hour, "
            "and weather aggregated over the 11 grid points, taken from the archived forecast issued k days before the "
            "target (Open-Meteo Previous Runs). That matches how the model is used live and avoids look-ahead leakage. "
            "The weather features are DK, German, Dutch and Swedish wind, offshore wind, DK and German solar radiation, "
            "cloud cover, temperature, and 24 h and 72 h rolling wind means. The model is scikit-learn's "
            "HistGradientBoostingRegressor with L1 loss, 300 iterations, learning rate 0.05, 31 leaves, minimum leaf "
            "size 60, L2 regularisation 2 and native NaN handling. The 80% interval comes from two quantile models "
            "(τ = 0.1 and 0.9) trained on data older than 90 days, then widened per lead by a split-conformal correction, "
            "the 0.85-quantile of non-conformity scores on the last 90 days. A walk-forward backtest with quarterly refits "
            "(Jan 2025 to Dec 2026, 103,818 forecasts) gave MAE 17.8 to 24.7 øre/kWh for D+2 to D+7 against 25.8 to 29.1 "
            "for the best simple baseline (hourly profile of the last 7 days), and it found the cheapest of the six days in "
            "57% of the weeks (guessing: 17%). Adding the longer-term level and volatility features cut the error by about "
            "7% and removed most of the under-forecasting seen when prices rose in 2026. From D+4 the app replaces the model's hourly "
            "shape with the 7-day profile, since the hybrid was better at picking charging windows. Limitations: no "
            "fuel, carbon, hydro, outage or interconnector features, only one price regime (2024 to 2026), and live "
            "inference feeds the latest forecast in as every lead's input."
        )
    st.markdown("##### And what is machine learning, anyway?")
    m5, mhs, mme, mcs = st.tabs(["Like I'm 5", "High schooler", "Mechanical engineer", "Computer scientist"])
    with m5:
        st.write(
            "Usually you teach a computer by giving it exact instructions, like a recipe. With machine learning you do "
            "something different: you show it lots and lots of examples and let it work out the recipe by itself. It's a "
            "bit like how you learned what a dog is. Nobody gave you a rule, you just saw many dogs and many things "
            "that were not dogs, and after a while you could tell. We show the computer thousands of days: what the "
            "weather forecast said and what the price turned out to be. It notices things like 'when it is windy, the "
            "price is low', and later, when it sees a new day it has never seen, it makes a guess using what it learned. "
            "It can be wrong, especially if the new day looks very different from the ones it learned from, like a "
            "really strange Christmas."
        )
    with mhs:
        st.write(
            "In normal programming a person writes the rules. In machine learning you give an algorithm data, both the "
            "inputs and the correct answers, and it works out the rules itself by adjusting a lot of internal numbers "
            "(called parameters) until its predictions come close to the correct answers. This is the same idea as "
            "drawing a best-fit line through points in a maths class (y = ax + b), except that there can be thousands of "
            "numbers to adjust and many inputs at once. The important part is testing: you keep some data hidden "
            "during learning and check the model on it afterwards. A model that only memorised the examples is like a "
            "student who learned last year's exam answers by heart. It does well on old questions and fails on new ones. "
            "This is called overfitting. A model finds patterns, not reasons: it can learn that two things go together "
            "without knowing why, and if you feed it poor data you get poor predictions."
        )
    with mme:
        st.write(
            "Think of it as system identification. Instead of deriving the equations of a system from physics, you "
            "fit a flexible function y = f(x; θ) to measured input and output data by minimising an error measure, the "
            "loss, in the same spirit as least-squares curve fitting but with a function that can bend to almost any "
            "shape. The parameters θ are found by an optimiser, and in gradient boosting this happens one term at a time: "
            "each new small model is fitted to the leftover error of all the previous ones, like adding correction terms "
            "until the residuals are small. Validation is done on data that was not used for fitting, like calibrating on "
            "one test run and checking on another. A model with too much freedom fits the measurement noise, like a "
            "high-order polynomial, and then does badly on a new run. It is reliable inside the range of operating "
            "conditions it was calibrated on and unreliable outside it, so a change in the market is like running the "
            "machine outside its calibrated envelope. It has no physical guarantees, and its uncertainty has to be "
            "measured from how large the errors were on the validation data."
        )
    with mcs:
        st.write(
            "Supervised learning means choosing a function f from a hypothesis class H that minimises the empirical risk "
            "on a dataset D = {(xᵢ, yᵢ)}, plus a regularisation term, in the hope that it generalises to unseen data from "
            "the same distribution. Gradient boosting builds f as an additive ensemble of shallow regression trees. Each "
            "tree is fitted by stagewise optimisation to the negative gradient (the pseudo-residuals) of the loss, "
            "scaled by a learning rate. The learning rate, the number of leaves, the minimum leaf size and the L2 penalty "
            "control the bias–variance trade-off. With time series the usual i.i.d. assumption fails and random "
            "cross-validation leaks the future into training, so evaluation has to be walk-forward. Non-stationarity "
            "(covariate and concept shift, for example a changing generation mix or a new market resolution) degrades "
            "performance over time, so you monitor error by period and retrain, possibly with recency weights. Prediction "
            "intervals come from quantile loss plus conformal calibration on held-out data. None of this gives causal "
            "guarantees: the model captures associations in the data it was trained on."
        )
    with st.expander("Using the app on a phone"):
        st.markdown(
            "- **Add it to the home screen** so it opens like an app. On an iPhone: open the page in Safari, press the share button, "
            "then 'Add to Home Screen'. On Android: open it in Chrome, press the three dots, then 'Add to Home screen' or 'Install app'.\n"
            "- The phone layout switches on by itself. If it ever does not, add `?layout=phone` to the end of the web address and save that as the bookmark.\n"
            "- Choose the page you want in the box at the top. The settings are in the box called 'Settings' right below it.\n"
            "- Swipe up and down on the page as usual. Press a tile or a bar to see its details."
        )
    st.caption("Accuracy figures come from the backtest in `forecast/backtest.py`. The model is retrained from time to time.")


def style_fig(fig, height=360, **kw):
    margin = kw.pop("margin", dict(l=10, r=10, t=30, b=10))
    if MOBILE:
        height = min(height, 300)
    fig.update_layout(height=height, margin=margin, plot_bgcolor="white", paper_bgcolor="white",
                      font=dict(color=DARK), **kw)
    return fig


def stats_view():
    path = HERE / "forecast" / "stats.json"
    if not path.exists():
        st.info("No statistics file found. Run `make_stats.py` and add `forecast/stats.json` to the repository.")
        return
    raw = path.read_bytes()
    try:                                       # normally UTF-8; files written on Windows by older versions may be cp1252
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    S = json.loads(text)
    meta, days, months = S["meta"], S["days"], S["months"]
    st.subheader("Danish electricity prices in numbers")
    st.caption(
        f"DK1 spot prices from {meta['from']} to {meta['to']} ({meta['hours']:,} hours, average {meta['mean']:.0f} øre/kWh "
        "before VAT, tariffs and taxes). Patterns are shown relative to the surrounding week, day or month, so that "
        "expensive years like 2022 do not drown them."
    )
    st.markdown("##### Did you know?")
    for h in S["headlines"]:
        st.markdown(f"- {h}")

    t1, t2, t3, t4, t5, t6 = st.tabs(["Week and day", "Months and years", "The moon", "Holidays and records",
                                      "Negative prices", "Weather"])
    hours = [f"{h:02d}" for h in range(24)]
    with t1:
        st.markdown("**When in the week is it cheap?** Each cell is how much cheaper (green) or more expensive (red) "
                    "that hour is than the average hour of the same week.")
        fig = go.Figure(go.Heatmap(z=S["weekly_heat"], x=hours, y=days, colorscale="RdYlGn_r", zmid=0,
                                   colorbar=dict(title="%"),
                                   hovertemplate="%{y} %{x}:00<br>%{z:+.0f}% vs the week<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        plot(style_fig(fig, 340))
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Hour of the day, by season** (% vs the day's average)")
            fig = go.Figure()
            for season, vals in S["season_hours"].items():
                fig.add_scatter(x=hours, y=vals, mode="lines", name=season)
            fig.add_hline(y=0, line_color="#9aa5a1", line_width=1)
            plot(style_fig(fig, 320, legend=dict(orientation="h", y=-0.15)))
        with c2:
            st.markdown("**Weekday** (% vs the week's average, with 95% range)")
            wd = S["weekday"]
            fig = go.Figure(go.Bar(x=days, y=wd["mean"], marker_color=BLUE,
                                   error_y=dict(type="data", array=[1.96 * v for v in wd["sem"]])))
            fig.add_hline(y=0, line_color="#9aa5a1", line_width=1)
            plot(style_fig(fig, 320))
    with t2:
        st.markdown("**Average spot price per month (øre/kWh)**")
        mt = S["month_table"]
        fig = go.Figure(go.Heatmap(z=mt["values"], x=[m[:3] for m in months], y=[str(y) for y in mt["years"]],
                                   colorscale="YlOrRd", texttemplate="%{z:.0f}",
                                   hovertemplate="%{y} %{x}: %{z:.0f} øre/kWh<extra></extra>", colorbar=dict(title="øre")))
        fig.update_yaxes(autorange="reversed")
        plot(style_fig(fig, 300))
        mr = S["month_rel"]
        st.markdown(f"**Which months are cheap?** Each month vs the average of its year (%), mean of {mr['years']} full years; "
                    "the line shows the best and worst year.")
        up = [b - a for a, b in zip(mr["mean"], mr["max"])]
        dn = [a - b for a, b in zip(mr["mean"], mr["min"])]
        fig = go.Figure(go.Bar(x=[m[:3] for m in months], y=mr["mean"], marker_color=BLUE,
                               error_y=dict(type="data", array=up, arrayminus=dn)))
        fig.add_hline(y=0, line_color="#9aa5a1", line_width=1)
        plot(style_fig(fig, 320))
        st.caption("With only a few years of data, a 'cheap month' is as much about that year's weather and gas price as about the calendar.")
        tr = S.get("trends")
        if tr and len(tr["years"]) >= 2:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**The solar duck:** how much dearer the evening (19–21) is than the midday (12–14) in May–August, per year (% of the day's average)")
                fig = go.Figure(go.Bar(x=[str(y) for y in tr["years"]], y=tr["duck"], marker_color=BLUE))
                plot(style_fig(fig, 280))
            with c2:
                st.markdown("**The roller coaster:** average gap between the dearest and cheapest hour of a day, per year (% of the day's average)")
                fig = go.Figure(go.Bar(x=[str(y) for y in tr["years"]], y=tr["swing"], marker_color=BLUE))
                plot(style_fig(fig, 280))
    with t3:
        st.markdown("**Does the moon move the price?** Price of each day vs the surrounding 29 days, by moon phase. "
                    "Bars show the average over all lunar cycles in the data, whiskers the 95% range.")
        mo = S["moon"]
        fig = go.Figure(go.Bar(
            x=[m["phase"] for m in mo], y=[m["mean"] for m in mo],
            marker_color=[DARK if m["phase"] == "Full moon" else BLUE for m in mo],
            error_y=dict(type="data", array=[m["ci"] for m in mo])))
        fig.add_hline(y=0, line_color="#9aa5a1", line_width=1)
        fig.update_yaxes(title="% vs surrounding month")
        plot(style_fig(fig, 340))
        sig = [m["phase"] for m in mo if abs(m["mean"]) > m["ci"]]
        st.markdown(
            f"{mo[0]['cycles']} lunar cycles. "
            + (f"Only {', '.join(sig)} stand out from zero. " if sig else "Every bar's range includes zero. ")
            + "With eight phases tested, one will look 'significant' by pure chance about a third of the time, and the moon "
              "has no known way to change what wind turbines and power plants do. Weather drives prices, and the moon does not drive weather. "
              "Conclusion: save the full-moon charging plans for the werewolves."
        )
    with t4:
        st.markdown("**Public holidays** vs the other weekdays of the same week (% in the daily average price; only holidays falling on a weekday).")
        hol = S["holidays"]
        if hol:
            fig = go.Figure(go.Bar(y=[h["name"] for h in hol], x=[h["effect"] for h in hol], orientation="h",
                                   marker_color=BLUE, hovertext=[f"{h['name']}: {h['effect']:+.0f}% ({h['years']} times)" for h in hol],
                                   hoverinfo="text"))
            fig.add_vline(x=0, line_color="#9aa5a1", line_width=1)
            plot(style_fig(fig, max(260, 26 * len(hol) + 60)))
        rec = S["records"]
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Cheapest hours ever** (øre/kWh)")
            st.dataframe(pd.DataFrame(rec["cheapest_hours"]).rename(columns={"when": "When", "price": "Price"}),
                         hide_index=True, width="stretch")
        with c2:
            st.markdown("**Most expensive hours ever** (øre/kWh)")
            st.dataframe(pd.DataFrame(rec["dearest_hours"]).rename(columns={"when": "When", "price": "Price"}),
                         hide_index=True, width="stretch")
        st.markdown(f"- Cheapest day: **{rec['cheapest_day']['when']}**, {rec['cheapest_day']['price']:.0f} øre/kWh on average\n"
                    f"- Most expensive day: **{rec['dearest_day']['when']}**, {rec['dearest_day']['price']:.0f} øre/kWh on average")
        st.markdown("**Biggest price swings within one day**")
        st.dataframe(pd.DataFrame(rec["biggest_swings"]).rename(columns={"when": "Day", "min": "Lowest hour", "max": "Highest hour"}),
                     hide_index=True, width="stretch")
        if rec.get("negative_streak"):
            ns = rec["negative_streak"]
            st.markdown(f"**Longest stretch of negative prices:** {ns['hours']} hours in a row, {ns['from']} to {ns['to']}.")
        bf = S.get("black_friday")
        if bf:
            st.markdown("---")
            st.markdown("**After Black Friday: is everyone using their new appliances?** Average price in the 7 days after Black Friday vs the 7 days before, "
                        "per year. The shaded band is what a normal autumn week does (the middle 80% of all other autumn weeks).")
            p = bf["placebo"]
            fig = go.Figure(go.Bar(x=[str(y["year"]) for y in bf["years"]], y=[y["change"] for y in bf["years"]], marker_color=BLUE))
            fig.add_hrect(y0=p["p10"], y1=p["p90"], fillcolor="rgba(20,115,230,0.12)", line_width=0)
            fig.add_hline(y=p["median"], line_color="#9aa5a1", line_dash="dot")
            fig.update_yaxes(title="% change")
            plot(style_fig(fig, 300))
            st.caption(f"Average {bf['avg']:+.1f}%. Autumn gets colder and darker every week, so prices usually rise a little: the median autumn week changes {p['median']:+.1f}% "
                       f"({p['n']} weeks compared). Black Friday week ranks higher than {bf['percentile']:.0f}% of them.")
        nb = S.get("neighbour_holidays")
        if nb:
            st.markdown("---")
            st.markdown("**Neighbours' public holidays** that Denmark does not share (weekdays only), vs the other weekdays of the same week (%, 95% range)")
            names = list(nb["countries"])
            fig = go.Figure(go.Bar(x=names, y=[nb["countries"][n]["mean"] for n in names], marker_color=BLUE,
                                   error_y=dict(type="data", array=[nb["countries"][n]["ci"] for n in names]),
                                   hovertext=[f"{n}: {nb['countries'][n]['mean']:+.1f}% ({nb['countries'][n]['n']} days)" for n in names],
                                   hoverinfo="text"))
            fig.add_hline(y=0, line_color="#9aa5a1", line_width=1)
            plot(style_fig(fig, 300))
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Biggest drops**")
                st.dataframe(pd.DataFrame(nb["lowest"]).rename(columns={"country": "Country", "name": "Holiday", "effect": "% vs week", "times": "Times"}),
                             hide_index=True, width="stretch")
            with c2:
                st.markdown("**Biggest rises**")
                st.dataframe(pd.DataFrame(nb["highest"]).rename(columns={"country": "Country", "name": "Holiday", "effect": "% vs week", "times": "Times"}),
                             hide_index=True, width="stretch")
            st.caption("Interconnectors tie DK1 to Germany, Norway, Sweden, the Netherlands and Britain, so their demand matters a little. "
                       "Single holidays are based on a handful of days, so only the bars with whiskers clear of zero mean much.")
        f13 = S.get("friday13")
        if f13:
            st.markdown("---")
            st.markdown(f"**Superstition corner: Friday the 13th** is on average **{f13['mean']:+.1f}%** vs the other Fridays of the same month "
                        f"(95% range ±{f13['ci']:.1f}%, {f13['n']} times).")
    with t5:
        ny = S["negative_years"]
        st.markdown("**Hours with a negative price, per year**")
        fig = go.Figure(go.Bar(x=[str(y["year"]) for y in ny], y=[y["hours"] for y in ny], marker_color=BLUE,
                               hovertext=[f"{y['year']}: {y['hours']} hours ({y['share']}% of the year)" for y in ny], hoverinfo="text"))
        plot(style_fig(fig, 280))
        st.markdown("**When do they happen?** Share of hours with a negative price, by month and hour of the day (%).")
        fig = go.Figure(go.Heatmap(z=S["negative_heat"], x=hours, y=[m[:3] for m in months], colorscale="Blues",
                                   colorbar=dict(title="%"), hovertemplate="%{y} %{x}:00: %{z:.0f}% of hours<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        plot(style_fig(fig, 340))
        st.caption("A negative price means producers pay to deliver power, typically when it is very windy or sunny and demand is low. "
                   "Your own bill follows the spot price, but tariffs and taxes keep the all-in price positive.")
    with t6:
        wx = S.get("weather")
        if not wx:
            st.info("No weather data was available when the statistics were made.")
        else:
            st.markdown("**Price vs weather.** Average DK1 price relative to its own 30-day average (%), by forecast weather.")
            panels = [("wind_dk", "Wind in Denmark (m/s at 80 m)"), ("wind_de", "Wind in northern Germany (m/s at 80 m)"),
                      ("temp_dk", "Temperature in Denmark (°C)")]
            cols = st.columns(len(panels))
            for col, (key, title) in zip(cols, panels):
                rows = wx.get(key)
                if not rows:
                    continue
                with col:
                    st.markdown(f"**{title}**")
                    fig = go.Figure(go.Bar(x=[r["label"] for r in rows], y=[r["mean"] for r in rows], marker_color=BLUE,
                                           hovertext=[f"{r['label']}: {r['mean']:+.0f}% ({r['n']} hours)" for r in rows], hoverinfo="text"))
                    fig.add_hline(y=0, line_color="#9aa5a1", line_width=1)
                    plot(style_fig(fig, 300))
            st.caption("This is the same relationship the forecast model uses. It shows association, not proof of cause: windy periods are also often mild and wet.")
            sm = S.get("storm")
            if sm:
                st.markdown("---")
                st.markdown("**Storms: do turbines shutting down make power expensive?** Modern turbines stop at about 25 m/s. "
                            "Price vs the strongest wind (120 m) at any of five Danish sites, in % vs the month's average:")
                fig = go.Figure(go.Bar(x=[r["label"] for r in sm], y=[r["mean"] for r in sm], marker_color=BLUE,
                                       hovertext=[f"{r['label']} m/s: {r['mean']:+.0f}% ({r['n']} hours)" for r in sm], hoverinfo="text"))
                fig.add_hline(y=0, line_color="#9aa5a1", line_width=1)
                plot(style_fig(fig, 300))
                st.caption("Hours in each group: " + ", ".join(f"{r['label']}: {r['n']}" for r in sm) +
                           ". Rare groups are noisy. Denmark's turbines are only part of the picture, because Germany and the Netherlands have wind too, and the price follows the whole region.")
            dk = S.get("dunkelflaute")
            if dk:
                st.markdown("---")
                st.markdown("**Dunkelflaute: calm, cloudy winter days.** November to February days with little wind in Denmark and Germany "
                            f"(lowest fifth, under {dk['wind_limit']} m/s) and at least 80% cloud.")
                c1, c2, c3 = st.columns(3)
                c1.metric("Calm and cloudy days", f"{dk['mean']:+.0f}%", help="vs the surrounding month's average")
                c1.caption(f"{dk['days']} days in {dk['episodes']} episodes" + (f", ±{dk['ci']:.0f}%" if dk.get("ci") is not None else ""))
                c2.metric("Other winter days", f"{dk['other']:+.0f}%")
                c3.markdown("**Dearest such days** (øre/kWh)")
                c3.dataframe(pd.DataFrame(dk["worst"]).rename(columns={"day": "Day", "price": "Price"}), hide_index=True, width="stretch")
    st.caption("Statistics are calculated from the same price history the forecast was trained on, and refreshed when the data is.")


SUN_DIRECTIONS = {"South": 0, "South-east": -45, "South-west": 45, "East": -90, "West": 90}


@st.cache_data(ttl=3 * 3600, show_spinner="Loading sun forecast…")
def load_sun(lat: float, lon: float, tilt: float, azimuth: float):
    """Open-Meteo: irradiance on a tilted panel for the next 8 days, plus daily sunshine hours."""
    params = {
        "latitude": lat, "longitude": lon, "hourly": "global_tilted_irradiance,shortwave_radiation,cloud_cover",
        "daily": "sunshine_duration", "tilt": tilt, "azimuth": azimuth, "forecast_days": 8, "timezone": "Europe/Copenhagen",
    }
    r = requests.get(OPEN_METEO, params=params, timeout=60)
    r.raise_for_status()
    j = r.json()
    h = pd.DataFrame(j["hourly"])
    h["time"] = pd.to_datetime(h["time"])
    dly = pd.DataFrame(j["daily"])
    dly["time"] = pd.to_datetime(dly["time"])
    return h, dly


def sun_view():
    st.subheader("Sun forecast for solar panels")
    st.caption("Weather-model forecast of the sunshine hitting the panels, turned into an estimate of how much electricity they make. "
               "Useful for deciding when to charge from the sun instead of from the grid.")
    with st.expander("Location and panels", expanded=False):
        c1, c2, c3 = st.columns(3)
        lat = c1.number_input("Latitude", value=56.17, format="%.2f", help="Default: Silkeborg")
        lon = c1.number_input("Longitude", value=9.55, format="%.2f")
        kwp = c2.number_input("Panel size (kWp)", 0.5, 50.0, 6.0, 0.5, help="The peak power printed on the inverter or the contract.")
        direction = c2.selectbox("Panels face", list(SUN_DIRECTIONS), index=0)
        tilt = c3.number_input("Tilt (degrees)", 0, 90, 35, help="0 = flat, 90 = vertical. Most roofs are 25 to 45.")
        pr = c3.number_input("Performance factor", 0.4, 1.0, 0.80, 0.01,
                             help="Real output compared with the ideal. 0.75 to 0.85 is typical; lower with shade, dirt or snow.")
        cons = c1.number_input("Car consumption (kWh/100 km)", 8.0, 40.0, 18.0, 0.5)
    try:
        h, dly = load_sun(round(lat, 2), round(lon, 2), float(tilt), float(SUN_DIRECTIONS[direction]))
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not load the sun forecast: {e}")
        return

    # Open-Meteo values are the mean over the PRECEDING hour, so the hour ends at 'time'.
    h["start"] = h["time"] - pd.Timedelta(hours=1)
    h["kw"] = h["global_tilted_irradiance"].fillna(0).clip(lower=0) / 1000.0 * kwp * pr
    h["day"] = h["start"].dt.normalize()
    sunshine = dict(zip(dly["time"].dt.normalize(), dly["sunshine_duration"].fillna(0) / 3600.0))
    rows = []
    for day, g in h.groupby("day"):
        peak = g["kw"].max()
        if peak > 0.05:
            on = g[g["kw"] >= 0.25 * peak]
            best = f"{on['start'].min():%H}–{on['start'].max() + pd.Timedelta(hours=1):%H}"
        else:
            best = "–"
        kwh = g["kw"].sum()
        rows.append({"day": day, "label": f"{day:%a %d %b}", "kwh": kwh, "peak": peak, "sun": sunshine.get(day, 0.0),
                     "km": kwh / cons * 100, "best": best})
    days = pd.DataFrame(rows)
    days = days[days["day"] >= pd.Timestamp.now(tz=TZ).normalize().tz_localize(None)].reset_index(drop=True)

    top = days.loc[days["kwh"].idxmax()]
    items = [("Today", f"{days.iloc[0]['kwh']:.1f} kWh", f"{days.iloc[0]['sun']:.1f} sun hours, about {days.iloc[0]['km']:.0f} km of driving")]
    if len(days) > 1:
        items.append(("Tomorrow", f"{days.iloc[1]['kwh']:.1f} kWh", f"{days.iloc[1]['sun']:.1f} sun hours, about {days.iloc[1]['km']:.0f} km"))
    items.append(("Sunniest day", f"{top['label']}", f"{top['kwh']:.1f} kWh, {top['sun']:.1f} sun hours, about {top['km']:.0f} km"))
    cards(items)

    fig = go.Figure(go.Bar(
        x=days["label"], y=days["kwh"], marker_color="#f2b134", text=[f"{v:.1f}" for v in days["kwh"]], textposition="outside",
        hovertext=[f"{r.label}: {r.kwh:.1f} kWh, {r.sun:.1f} sun hours" for r in days.itertuples()], hoverinfo="text"))
    fig.update_yaxes(title="kWh per day", rangemode="tozero")
    plot(style_fig(fig, 280))

    st.markdown("**Per day**")
    table = pd.DataFrame({
        "Day": days["label"], "Sun hours": days["sun"].map(lambda v: f"{v:.1f}"),
        "Expected (kWh)": days["kwh"].map(lambda v: f"{v:.1f}"), "≈ km of driving": days["km"].map(lambda v: f"{v:.0f}"),
        "Peak (kW)": days["peak"].map(lambda v: f"{v:.1f}"), "Best hours": days["best"]})
    st.dataframe(table.drop(columns=["Peak (kW)"]) if MOBILE else table, hide_index=True, width="stretch")

    hh = h[h["day"].isin(days["day"])]
    x = hh["start"] + pd.Timedelta(minutes=30)
    fig = go.Figure(go.Bar(x=x, y=hh["kw"], width=3600 * 1000 * 0.9, marker_color="#f2b134",
                           hovertext=[f"{t:%a %H}–{t + pd.Timedelta(hours=1):%H}: {v:.1f} kW" for t, v in zip(hh["start"], hh["kw"])],
                           hoverinfo="text"))
    add_day_labels(fig, hh["start"].min(), hh["start"].max() + pd.Timedelta(hours=1), lambda d: f"{pd.Timestamp(d):%a %d %b}")
    fig.update_yaxes(title="kW", rangemode="tozero")
    fig.update_xaxes(tickformat="%H", dtick=6 * 3600 * 1000)
    plot(style_fig(fig, 320, margin=dict(l=10, r=10, t=56, b=10)))
    st.caption("Estimate = forecast sunshine on a panel with your tilt and direction × panel size × performance factor. "
               "The next 2 to 3 days are the most reliable; clouds are hard to forecast further out. In winter the sun is low, "
               "snow or shade can cut output, and the numbers are small. Compare a few days with the inverter's app and "
               "adjust the performance factor until they match.")


def best_blocks(prices, avail, m, k):
    """Cheapest way to pick m hours in at most k separate runs (dynamic programming).
    prices: price per hour, avail: which hours may be used. Returns (list of (first, last_exclusive), total) or None."""
    n = len(prices)
    INF = float("inf")
    f = np.full((n + 1, m + 1, k + 1, 2), INF)
    prev = np.zeros((n + 1, m + 1, k + 1, 2, 3), dtype=np.int16)
    took = np.zeros((n + 1, m + 1, k + 1, 2), dtype=bool)
    f[0, 0, 0, 0] = 0.0
    for t in range(n):
        for j in range(m + 1):
            for c in range(k + 1):
                for st_ in (0, 1):
                    cur = f[t, j, c, st_]
                    if cur == INF:
                        continue
                    if cur < f[t + 1, j, c, 0]:                      # skip this hour
                        f[t + 1, j, c, 0] = cur
                        prev[t + 1, j, c, 0] = (j, c, st_)
                        took[t + 1, j, c, 0] = False
                    if avail[t] and j < m:                           # charge in this hour
                        nc = c if st_ == 1 else c + 1
                        if nc <= k and cur + prices[t] < f[t + 1, j + 1, nc, 1]:
                            f[t + 1, j + 1, nc, 1] = cur + prices[t]
                            prev[t + 1, j + 1, nc, 1] = (j, c, st_)
                            took[t + 1, j + 1, nc, 1] = True
    end = [(f[n, m, c, st_], c, st_) for c in range(k + 1) for st_ in (0, 1)]
    best, c, st_ = min(end)
    if best == INF:
        return None
    chosen, j = [], m
    for t in range(n, 0, -1):
        pj, pc, ps = prev[t, j, c, st_]
        if took[t, j, c, st_]:
            chosen.append(t - 1)
        j, c, st_ = int(pj), int(pc), int(ps)
    chosen.sort()
    blocks = []
    for i in chosen:
        if blocks and blocks[-1][1] == i:
            blocks[-1][1] = i + 1
        else:
            blocks.append([i, i + 1])
    return [tuple(b) for b in blocks], float(best)


def plan_view(area, settings, live_mode, total):
    st.subheader("Charging plan")
    st.caption("The cheapest hours to charge, using tomorrow's known prices and the forecast for the days after. "
               "Compare charging in one go with splitting it over two or three sessions.")
    ctx = week_frame(area, settings, live_mode, total)
    if ctx is None:
        return
    d, now = ctx["d"].copy(), ctx["now"]
    d = d.sort_values("start").reset_index(drop=True)
    day_labels = {x: f"{x:%a %d %b}" for x in sorted(d["day"].unique())}

    c1, c2, c3 = st.columns(3)
    energy = c1.number_input("Energy to charge (kWh)", 1.0, 200.0, 30.0, 1.0, help="How much the battery needs, not its size.")
    power = c2.number_input("Charger power (kW)", 1.4, 22.0, 11.0, 0.1,
                            help="3.7 kW = single phase 16 A, 7.4 kW = single phase 32 A, 11 kW = three phase 16 A.")
    m = max(1, int(np.ceil(energy / power - 1e-9)))
    c3.metric("Charging time", f"{energy / power:.1f} hours")
    c3.caption(f"Planned as {m} hour{'s' if m != 1 else ''}, with the energy spread evenly over them.")

    labels = list(day_labels.values())
    first_ok = (now.floor("h") + pd.Timedelta(hours=1)).tz_localize(None)
    i0 = labels.index(day_labels[first_ok.normalize()]) if first_ok.normalize() in day_labels else 0
    p1, p2 = st.columns(2)
    from_day = p1.selectbox("Plugged in from", labels, index=i0)
    from_time = p2.time_input("at", value=first_ok.time(), key="plan_from_time")
    p3, p4 = st.columns(2)
    by_day = p3.selectbox("Ready by", labels, index=len(labels) - 1)
    by_time = p4.time_input("at ", value=pd.Timestamp("07:00").time(), key="plan_by_time")
    inv = {v: k for k, v in day_labels.items()}
    start_at = (inv[from_day] + pd.Timedelta(hours=from_time.hour, minutes=from_time.minute)).tz_localize(TZ)
    end_at = (inv[by_day] + pd.Timedelta(hours=by_time.hour, minutes=by_time.minute)).tz_localize(TZ)
    start_at = max(start_at, now.floor("h") + pd.Timedelta(hours=1))
    avail = ((d["start"] >= start_at) & (d["end"] <= end_at)).to_numpy()
    if avail.sum() < m:
        st.warning("There are not enough hours between 'plugged in' and 'ready by' for this charge. Allow more time or lower the energy.")
        return

    price = d["price"].to_numpy()
    per_kwh = energy / m                          # kWh in each charging hour
    def cost_of(idx):
        return per_kwh * float(price[idx].sum())

    plans = {}
    first = np.flatnonzero(avail)[:m]            # charge as soon as plugged in, in one run
    plans["Charge right away"] = [(int(first[0]), int(first[-1]) + 1)] if len(first) else None
    for k, name in ((1, "All in one go"), (2, "Two sessions"), (3, "Three sessions")):
        r = best_blocks(price, avail, m, k)
        plans[name] = r[0] if r else None
    cheap = np.sort(np.flatnonzero(avail)[np.argsort(price[avail])[:m]])
    runs = []
    for i in cheap:
        if runs and runs[-1][1] == i:
            runs[-1][1] = i + 1
        else:
            runs.append([i, i + 1])
    plans["Cheapest hours (any number of sessions)"] = [tuple(r) for r in runs]

    def idx_of(blocks):
        return np.concatenate([np.arange(a, b) for a, b in blocks])

    def describe(blocks):
        out = []
        for a, b in blocks:
            s0, e0 = d.loc[a, "start"], d.loc[b - 1, "end"]
            crosses = (e0 - pd.Timedelta(minutes=1)).date() != s0.date()      # runs past midnight: name the end day too
            out.append(f"{s0:%a %H}–{e0:%a %H}" if crosses else f"{s0:%a %H}–{e0:%H}")
        return " + ".join(out)

    base_cost = cost_of(idx_of(plans["Charge right away"]))
    rows, sel = [], {}
    for name, blocks in plans.items():
        if not blocks:
            continue
        idx = idx_of(blocks)
        cst = cost_of(idx)
        avg = float(price[idx].mean())
        lo, hi = float(d.loc[idx, "lo_total"].mean()) * energy, float(d.loc[idx, "hi_total"].mean()) * energy
        sel[name] = idx
        rows.append({"Plan": name, "Sessions": len(blocks), "When": describe(blocks), "Average (kr/kWh)": kr(avg),
                     "Total cost (kr)": f"{cst:.0f}".replace(".", ","), "Likely range (kr)": f"{lo:.0f} – {hi:.0f}",
                     "Saving vs charging right away": f"{base_cost - cst:.0f} kr ({(base_cost - cst) / base_cost:+.0%})".replace("+", "").replace(".", ",") if base_cost > 0 else "–",
                     "Certainty": d.loc[idx, "conf"].map({"known": 0, "good": 1, "fair": 2, "rough": 3}).max()})
    certainty = {0: "known", 1: "good", 2: "fair", 3: "rough"}
    for r in rows:
        r["Certainty"] = certainty[int(r["Certainty"])]
    table = pd.DataFrame(rows)
    if MOBILE:
        for r in rows:
            with st.container(border=True):
                st.markdown(f"**{r['Plan']}** · {r['Sessions']} session{'s' if r['Sessions'] != 1 else ''}")
                st.markdown(r["When"])
                st.caption(f"avg {r['Average (kr/kWh)']} kr/kWh · total {r['Total cost (kr)']} kr (likely {r['Likely range (kr)']}) · "
                           f"saves {r['Saving vs charging right away']} · {r['Certainty']}")
    else:
        st.dataframe(table, hide_index=True, width="stretch")

    one = cost_of(idx_of(plans["All in one go"])) if plans.get("All in one go") else None
    two = cost_of(idx_of(plans["Two sessions"])) if plans.get("Two sessions") else None
    three = cost_of(idx_of(plans["Three sessions"])) if plans.get("Three sessions") else None
    if one is not None and two is not None and three is not None:
        st.markdown(f"**Is it worth splitting?** Two sessions save **{one - two:.0f} kr** compared with one go, "
                    f"three sessions **{one - three:.0f} kr**. Every split means plugging in (or the charger starting) more than once, "
                    "so the extra saving has to be worth the planning. A smart charger or a timer in the car can do it for you.")

    pick = st.radio("Show on the chart", [n for n in plans if plans[n]], horizontal=True, index=min(1, len(sel) - 1))
    x = d["start"].dt.tz_localize(None) + pd.Timedelta(minutes=30)
    colors = np.where(np.isin(np.arange(len(d)), sel[pick]), "#0f8f74", np.where(avail, "#b4c3d6", "#e3e7ea"))
    fig = go.Figure(go.Bar(x=x, y=d["price"], width=3600 * 1000 * 0.9, marker_color=list(colors),
                           hovertext=[f"{r.start:%a %H}–{r.end:%H}: {kr(r.price)} kr/kWh ({r.conf})" for r in d.itertuples()],
                           hoverinfo="text"))
    add_day_labels(fig, d["start"].min().tz_localize(None), d["end"].max().tz_localize(None), lambda dd: f"{pd.Timestamp(dd):%a %d %b}")
    fig.update_yaxes(title="kr/kWh (all included)", rangemode="tozero")
    fig.update_xaxes(tickformat="%H", dtick=6 * 3600 * 1000)
    plot(style_fig(fig, 340, margin=dict(l=10, r=10, t=56, b=10)))
    st.caption("Green = the hours charged in the chosen plan, blue-grey = hours you could have used, pale = outside your plugged-in window. "
               "Only tomorrow's prices are certain; the later days are estimates and the plan will change as the real prices are published each afternoon. "
               "The hourly plan assumes the charger can start and stop within the hour.")


def find_window_hourly(d: pd.DataFrame, hours: int, now: pd.Timestamp):
    """Cheapest run of `hours` consecutive hours (data is hourly here), starting from now."""
    n = hours
    if len(d) < n:
        return None
    starts, ends = list(d["start"]), list(d["end"])
    csum = np.concatenate([[0.0], np.cumsum(d["price"].to_numpy())])
    best = None
    for i in range(len(d) - n + 1):
        j = i + n - 1
        if ends[i] <= now or starts[j] - starts[i] != pd.Timedelta(hours=n - 1):
            continue
        avg = (csum[i + n] - csum[i]) / n
        if best is None or avg < best["avg"] - 1e-9:
            best = {"i": i, "n": n, "avg": avg, "start": starts[i], "end": ends[j]}
    return best


# ----------------------------------------------------------------------------
# Title and navigation (before the settings, so that on a phone the Settings box comes right below the menu)
# ----------------------------------------------------------------------------
VIEWS = ["Today and tomorrow", "Week ahead (estimate)", "Charging plan", "Sun forecast", "Statistics", "How the forecast works"]
if MOBILE:
    st.markdown("### ⚡ Electricity price for charging")
    view = st.selectbox("View", VIEWS, label_visibility="collapsed")
else:
    st.title("⚡ Electricity price for charging")
    view = st.radio("View", VIEWS, horizontal=True, label_visibility="collapsed")

# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with (st.expander("⚙️ Settings") if MOBILE else st.sidebar):
    if not MOBILE:
        st.header("Settings")
    area = st.selectbox(
        "Price area",
        ["DK1", "DK2"],
        format_func=lambda a: "DK1 – West (Jutland, Funen)" if a == "DK1" else "DK2 – East (Zealand)",
    )
    hours = st.slider("Charging time needed (hours)", 1, 12, 6)
    use_deadline = st.checkbox("Must be finished by a certain time")
    by = st.time_input("Finished by", value=dtime(7, 0)) if use_deadline else None
    addon = st.number_input("Supplier add-on (øre/kWh, VAT included)", 0.0, 200.0, 10.0, 0.5)
    total = st.checkbox("Include transport and taxes", value=True)
    show_breakdown = st.checkbox(
        "Show price breakdown in tables", value=False,
        help="Adds electricity, transport and taxes columns to the tables and a tooltip to the tiles. "
             "The total price is always shown.")
    live_mode = st.radio(
        "Transport and tax rates",
        ["Live from Energinet", "My own values"],
        help="Live: DinEl's grid tariff and the national charges are read from Energinet's open data "
             "and update by themselves. Own values: the numbers below are used.",
    ) == "Live from Energinet"
    with (st.container(border=True) if MOBILE else st.expander("My own values (øre/kWh, VAT included)")):
        if MOBILE:
            st.markdown("**My own values (øre/kWh, VAT included)**")
        st.caption("Used when 'My own values' is chosen, or as a backup if live data is missing. "
                   "DinEl Tarif C: low 00–06, high 06–17 and 21–24, peak 17–21.")
        st.markdown("**Winter (Oct–Mar)**")
        w1, w2, w3 = st.columns(3)
        winter = [
            w1.number_input("Low", 0.0, 500.0, 8.60, 0.01, key="wl"),
            w2.number_input("High", 0.0, 500.0, 25.79, 0.01, key="wh"),
            w3.number_input("Peak", 0.0, 500.0, 77.35, 0.01, key="wp"),
        ]
        st.markdown("**Summer (Apr–Sep)**")
        s1, s2, s3 = st.columns(3)
        summer = [
            s1.number_input("Low", 0.0, 500.0, 7.69, 0.01, key="sl"),
            s2.number_input("High", 0.0, 500.0, 11.54, 0.01, key="sh"),
            s3.number_input("Peak", 0.0, 500.0, 30.00, 0.01, key="sp"),
        ]
        state = st.number_input("State taxes and Energinet tariffs", 0.0, 500.0, 14.13, 0.01)
        st.caption("Defaults are the 2027 winter rates. 2027 summer rates are not published yet.")
    if st.button("Refresh prices"):
        st.cache_data.clear()

settings = {"addon": addon, "total": total, "winter": winter, "summer": summer, "state": state}

# ----------------------------------------------------------------------------
# Main page
# ----------------------------------------------------------------------------
if view.startswith("Charging"):
    plan_view(area, settings, live_mode, total)
    st.stop()
if view.startswith("Sun"):
    sun_view()
    st.stop()
if view.startswith("Stat"):
    stats_view()
    st.stop()
if view.startswith("How"):
    explain_view()
    st.stop()
if view.startswith("Week"):
    week_view(area, settings, live_mode, total, hours, show_breakdown)
    st.stop()

try:
    raw, source, fetched, errors = load_prices()
except RuntimeError as e:
    st.error(f"Could not load prices. {e}")
    st.stop()

caption = f"Prices from {source}, fetched {fetched:%H:%M}."
if errors:
    caption += f" ({errors[0]})"
st.caption(caption)

now = pd.Timestamp.now(tz=TZ)
today, tomorrow = now.date(), (now + pd.Timedelta(days=1)).date()
recs, tariff_err = (load_tariffs() if (total and live_mode) else (None, None))
d = add_prices(raw[raw["area"] == area], settings, recs if live_mode else None).reset_index(drop=True)


def day_label(date) -> str:
    return "today" if date == today else "tomorrow" if date == tomorrow else str(date)


deadline = None
if by is not None:
    deadline = now.normalize().replace(hour=by.hour, minute=by.minute)
    if deadline <= now:
        deadline += pd.Timedelta(days=1)

tc1, tc2 = st.columns(2)
resolution = tc1.radio("Resolution", ["15 minutes", "1 hour"], index=1, horizontal=True, key="resolution",
                       help="The market sets a price for every quarter of an hour. An hour is the plain average of its four quarters.")
display = tc2.radio("Show as", ["Chart", "Table", "Tiles"], index=2, horizontal=True, key="display")
slot = SLOT if resolution == "15 minutes" else pd.Timedelta(hours=1)
if resolution == "1 hour":
    d = to_hourly(d)

w = find_window(d, hours, now, deadline, slot)
by_txt = f" before {by:%H:%M}" if by is not None else ""

with st.container(border=True):
    if w:
        starts_now = w["start"] <= now
        first = "Now" if starts_now else f"{w['start']:%H:%M}"
        st.markdown(f"##### Cheapest {hours} hour{'s' if hours != 1 else ''} to charge{by_txt}")
        st.markdown(f"# {first} – {w['end']:%H:%M}")
        when = "now" if starts_now else day_label(w["start"].date())
        st.caption(
            f"Starts {when} · average {kr(w['avg'])} kr/kWh, "
            f"against {kr(d['price'].mean())} kr/kWh for all loaded hours"
        )
    else:
        st.markdown(f"##### No {hours}-hour window found{by_txt}")
        st.caption("Try fewer hours or a later finish time. Tomorrow's prices arrive around 13:00.")

hourly = slot >= pd.Timedelta(hours=1)
cur = d[(d["start"] <= now) & (now < d["end"])]
today_rows, tom_rows = d[d["start"].dt.date == today], d[d["start"].dt.date == tomorrow]
items = []
if len(cur):
    label = f"Right now ({BAND_NAMES[int(cur.iloc[0]['band'])]} tariff)" if total else "Right now"
    items.append((label, f"{kr(cur.iloc[0]['price'])} kr", time_span(cur.iloc[0]["start"], cur.iloc[0]["end"], hourly)))
else:
    items.append(("Right now", "–", ""))
if len(today_rows):
    lo_r, hi_r = today_rows.loc[today_rows["price"].idxmin()], today_rows.loc[today_rows["price"].idxmax()]
    items.append(("Lowest today", f"{kr(lo_r['price'])} kr", time_span(lo_r["start"], lo_r["end"], hourly)))
    items.append(("Highest today", f"{kr(hi_r['price'])} kr", time_span(hi_r["start"], hi_r["end"], hourly)))
    items.append(("Average today", f"{kr(today_rows['price'].mean())} kr", ""))
else:
    items += [(n, "–", "") for n in ("Lowest today", "Highest today", "Average today")]
items.append(("Average tomorrow", f"{kr(tom_rows['price'].mean())} kr" if len(tom_rows) else "After 13:00", ""))
cards(items)

if total:
    lr = live_rates(recs, today) if (recs and live_mode) else None
    if not live_mode:
        st.caption("Transport and tax rates: your own values.")
    elif lr is not None:
        st.caption(
            f"Rates today from Energinet (øre/kWh, VAT included): grid low {lr['grid'][0]*100:.2f}, "
            f"high {lr['grid'][12]*100:.2f}, peak {lr['grid'][18]*100:.2f}; "
            f"state and Energinet charges {lr['state'][0]*100:.2f}."
        )
    if live_mode and tariff_err:
        st.caption(f"Could not refresh live tariffs ({tariff_err}). Using the last known or your own values.")
    elif live_mode and not d["live"].all():
        st.caption("Some later hours have no published tariff yet, so your own values are used for them.")

# ----------------------------------------------------------------------------
# Chart: dark = transport and taxes, blue = electricity (like AURA)
# ----------------------------------------------------------------------------
if display == "Tiles":
    show_tiles(d, slot, now, w, total and show_breakdown)
    st.caption("Total price per kWh including everything. Green = cheap, red = expensive. ★ marks the suggested charging window and the blue edge marks now.")
elif display == "Table":
    days = [x for x in (today, tomorrow) if (d["start"].dt.date == x).any()]
    pick = days[0] if len(days) == 1 else days[["Today", "Tomorrow"].index(
        st.radio("Day", ["Today", "Tomorrow"][:len(days)], horizontal=True, key="table_day"))]
    dd = d[d["start"].dt.date == pick]
    show_table(price_table(dd, slot, now, w, total and show_breakdown), len(dd))
    st.caption("Colours: green = cheap, red = expensive, compared within the day. ★ marks the suggested charging window. "
               "All prices are per kWh including VAT, add-on, transport and taxes (if switched on).")
else:
    local = d["start"].dt.tz_localize(None)  # wall-clock time for the axis
    x = local + slot / 2  # centre each bar in its time slot
    opacity = np.where(d["end"] <= now, 0.4, 1.0)
    tips = [
        f"{r.start:%a %H:%M} – {kr(r.price)} kr/kWh"
        + (f"<br>electricity {kr(r.elec)} · transport and taxes {kr(r.tariff)} ({BAND_NAMES[r.band]} tariff)" if total else "")
        for r in d.itertuples()
    ]
    bar_w = slot.total_seconds() * 1000 * 0.9

    fig = go.Figure()
    if total:
        fig.add_bar(x=x, y=d["tariff"], base=0, width=bar_w, name="Transport and taxes",
                    marker=dict(color=DARK, opacity=opacity), hovertext=tips, hoverinfo="text")
    fig.add_bar(x=x, y=d["elec"], base=d["tariff"], width=bar_w,
                name="Electricity (spot with VAT + add-on)",
                marker=dict(color=BLUE, opacity=opacity), hovertext=tips, hoverinfo="text")
    fig.update_layout(barmode="overlay")

    if w:
        fig.add_vrect(x0=w["start"].tz_localize(None), x1=w["end"].tz_localize(None),
                      fillcolor=DARK, opacity=0.10, line_width=0, layer="below")
    fig.add_shape(type="line", x0=now.tz_localize(None), x1=now.tz_localize(None), xref="x",
                  y0=0, y1=1, yref="paper", line=dict(color=DARK, width=1.5, dash="dot"))

    add_day_labels(fig, local.iloc[0], local.iloc[-1] + slot, lambda date: day_label(date).capitalize())

    fig.update_layout(
        height=420,
        margin=dict(l=10, r=10, t=56, b=10),
        legend=dict(orientation="h", yanchor="top", y=-0.12, x=0),
        yaxis=dict(title="kr/kWh", gridcolor="#e3e8e6", zerolinecolor="#9aa5a1"),
        xaxis=dict(tickformat="%H:%M", dtick=3 * 3600 * 1000, gridcolor="#eef1f0"),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(color=DARK),
    
        hovermode="closest",
    )
    plot(fig)
    st.caption("The shaded band is the suggested charging window. Faded bars are in the past.")

st.caption(
    "Data: Energinet, Energi Data Service (CC BY 4.0), with elprisenligenu.dk as backup. "
    "Day-ahead prices for tomorrow are published around 13:00, so nothing further ahead exists yet."
)
