"""EV charging prices for Denmark.

Day-ahead spot prices (Energinet / Nord Pool) plus supplier add-on, grid transport
and state taxes, with a finder for the cheapest charging window.
"""
from __future__ import annotations

import json
from datetime import time as dtime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

TZ = "Europe/Copenhagen"
SLOT = pd.Timedelta(minutes=15)
EDS_URL = "https://api.energidataservice.dk/dataset/DayAheadPrices"
BAND_NAMES = ["low", "high", "peak"]
BLUE, DARK = "#1473e6", "#1c1f22"

st.set_page_config(page_title="Charging prices – Denmark", page_icon="⚡", layout="wide")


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


# ----------------------------------------------------------------------------
# Price model
# ----------------------------------------------------------------------------
def add_prices(df: pd.DataFrame, s: dict) -> pd.DataFrame:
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
    d["tariff"] = (grid + s["state"]) / 100 if s["total"] else 0.0
    d["price"] = d["elec"] + d["tariff"]
    return d


def find_window(d: pd.DataFrame, hours: int, now: pd.Timestamp, deadline):
    n = hours * 4
    if len(d) < n:
        return None
    starts, ends = list(d["start"]), list(d["end"])
    csum = np.concatenate([[0.0], np.cumsum(d["price"].to_numpy())])
    best = None
    for i in range(len(d) - n + 1):
        j = i + n - 1
        if ends[i] <= now:
            continue
        if starts[j] - starts[i] != (n - 1) * SLOT:
            continue
        if deadline is not None and ends[j] > deadline:
            continue
        avg = (csum[i + n] - csum[i]) / n
        if best is None or avg < best["avg"] - 1e-9:
            best = {"i": i, "n": n, "avg": avg, "start": starts[i], "end": ends[j]}
    return best


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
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
    with st.expander("Transport and tax rates (øre/kWh, VAT included)"):
        st.caption("DinEl Tarif C. Low 00–06, high 06–17 and 21–24, peak 17–21.")
        st.markdown("**Winter (Oct–Mar)**")
        w1, w2, w3 = st.columns(3)
        winter = [
            w1.number_input("Low", 0.0, 500.0, 7.69, 0.01, key="wl"),
            w2.number_input("High", 0.0, 500.0, 23.08, 0.01, key="wh"),
            w3.number_input("Peak", 0.0, 500.0, 69.24, 0.01, key="wp"),
        ]
        st.markdown("**Summer (Apr–Sep)**")
        s1, s2, s3 = st.columns(3)
        summer = [
            s1.number_input("Low", 0.0, 500.0, 7.69, 0.01, key="sl"),
            s2.number_input("High", 0.0, 500.0, 11.54, 0.01, key="sh"),
            s3.number_input("Peak", 0.0, 500.0, 30.00, 0.01, key="sp"),
        ]
        state = st.number_input("State taxes and Energinet tariffs", 0.0, 500.0, 15.0, 0.01)
        st.caption("Grid rates change at New Year. Check them against the electricity bill.")
    if st.button("Refresh prices"):
        st.cache_data.clear()

settings = {"addon": addon, "total": total, "winter": winter, "summer": summer, "state": state}

# ----------------------------------------------------------------------------
# Main page
# ----------------------------------------------------------------------------
st.title("⚡ Electricity price for charging")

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
d = add_prices(raw[raw["area"] == area], settings).reset_index(drop=True)


def day_label(date) -> str:
    return "today" if date == today else "tomorrow" if date == tomorrow else str(date)


deadline = None
if by is not None:
    deadline = now.normalize().replace(hour=by.hour, minute=by.minute)
    if deadline <= now:
        deadline += pd.Timedelta(days=1)

w = find_window(d, hours, now, deadline)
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

cur = d[(d["start"] <= now) & (now < d["end"])]
c1, c2, c3 = st.columns(3)
if len(cur):
    label = f"Right now, per kWh ({BAND_NAMES[int(cur.iloc[0]['band'])]} tariff)" if total else "Right now, per kWh"
    c1.metric(label, f"{kr(cur.iloc[0]['price'])} kr")
else:
    c1.metric("Right now, per kWh", "–")
for col, date, name in ((c2, today, "Today, average"), (c3, tomorrow, "Tomorrow, average")):
    sel = d[d["start"].dt.date == date]
    col.metric(name, f"{kr(sel['price'].mean())} kr" if len(sel) else ("After 13:00" if date == tomorrow else "–"))

# ----------------------------------------------------------------------------
# Chart: dark = transport and taxes, blue = electricity (like AURA)
# ----------------------------------------------------------------------------
local = d["start"].dt.tz_localize(None)  # wall-clock time for the axis
x = local + SLOT / 2  # centre each bar in its quarter hour
opacity = np.where(d["end"] <= now, 0.4, 1.0)
tips = [
    f"{r.start:%a %H:%M} – {kr(r.price)} kr/kWh"
    + (f"<br>electricity {kr(r.elec)} · transport and taxes {kr(r.tariff)} ({BAND_NAMES[r.band]} tariff)" if total else "")
    for r in d.itertuples()
]
bar_w = SLOT.total_seconds() * 1000 * 0.9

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

first_ts = local.iloc[0]
for date in sorted(local.dt.date.unique()):
    midnight = pd.Timestamp(date)
    xpos = max(midnight, first_ts)
    if midnight > first_ts:
        fig.add_shape(type="line", x0=midnight, x1=midnight, xref="x", y0=0, y1=1, yref="paper",
                      line=dict(color="#c4ccd0", width=1))
    fig.add_annotation(x=xpos, y=1, xref="x", yref="paper", text=f"<b>{day_label(date).capitalize()}</b>",
                       showarrow=False, xanchor="left", yanchor="bottom")

fig.update_layout(
    height=420,
    margin=dict(l=10, r=10, t=40, b=10),
    legend=dict(orientation="h", yanchor="top", y=-0.12, x=0),
    yaxis=dict(title="kr/kWh", gridcolor="#e3e8e6", zerolinecolor="#9aa5a1"),
    xaxis=dict(tickformat="%H:%M", dtick=3 * 3600 * 1000, gridcolor="#eef1f0"),
    plot_bgcolor="white",
    hovermode="closest",
)
st.plotly_chart(fig, width="stretch")
st.caption("The shaded band is the suggested charging window. Faded bars are in the past.")

st.caption(
    "Data: Energinet, Energi Data Service (CC BY 4.0), with elprisenligenu.dk as backup. "
    "Day-ahead prices for tomorrow are published around 13:00, so nothing further ahead exists yet."
)
