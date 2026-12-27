"""Shared code for the week-ahead price forecast (used by backtest.py, train_final.py and the app).

Keeping the feature building in one place guarantees that the model sees exactly the same kind of
inputs when it is trained and when it makes a live forecast.

Timeline: on origin day D, right after the day-ahead prices for D+1 are published, we forecast the
hourly prices of days D+2 ... D+7. Known on day D: all prices up to the end of D+1 and the
weather forecasts. "lead" = number of days between D and the target day.
"""
import warnings

import numpy as np
import pandas as pd

try:
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB
except ImportError as e:  # pragma: no cover
    raise SystemExit("Please run:  pip install scikit-learn holidays") from e
try:
    import holidays
except ImportError:
    holidays = None

warnings.filterwarnings("ignore")
TZ = "Europe/Copenhagen"
LEADS = range(2, 8)
HOUR = pd.Timedelta(hours=1)
TREND_FEATURES = ["m90", "vol7", "trend7_30", "trend30_90", "vol7_rel"]
SCALE_FLOOR = 200.0        # DKK/MWh (20 oere/kWh): keeps the ratio target sensible when the level is very low
DK_SITES = ["horns_rev", "thisted", "aalborg", "aarhus", "kolding"]
DE_SITES = ["hamburg", "lower_saxony", "german_bight"]

# Weather points and variables (keep in sync with download_data.py)
LOCATIONS = {
    "horns_rev": (55.50, 7.90), "thisted": (56.95, 8.70), "aalborg": (57.05, 9.92),
    "aarhus": (56.15, 10.20), "kolding": (55.50, 9.47), "hamburg": (53.55, 9.99),
    "german_bight": (54.20, 7.00), "lower_saxony": (52.80, 9.00), "netherlands": (52.60, 4.60),
    "norway_south": (59.20, 7.50), "sweden_south": (56.60, 13.20),
}
VARIABLES = ["temperature_2m", "wind_speed_10m", "wind_speed_80m", "wind_speed_120m",
             "shortwave_radiation", "cloud_cover"]


# ----------------------------------------------------------------------------- data
def load(data_dir):
    p = pd.read_csv(data_dir / "prices_dk1.csv", parse_dates=["time_utc"])
    p["time_utc"] = pd.to_datetime(p["time_utc"], utc=True)
    price = p.set_index("time_utc")["dkk_mwh"].sort_index()
    w = pd.read_csv(data_dir / "weather_prevruns.csv", parse_dates=["time_utc"])
    w["time_utc"] = pd.to_datetime(w["time_utc"], utc=True)
    return price, w


def price_tables(price):
    """Day x hour table of prices (local time) and the rolling statistics known on each origin day."""
    loc = price.index.tz_convert(TZ)
    df = pd.DataFrame({"date": loc.tz_localize(None).normalize(), "hour": loc.hour, "p": price.to_numpy()})
    P = df.pivot_table(index="date", columns="hour", values="p", aggfunc="mean")
    P = P.reindex(pd.date_range(P.index.min(), P.index.max(), freq="D")).reindex(columns=range(24))
    dm = P.mean(axis=1)
    ds = P.std(axis=1)                                      # how much the price moves within each day
    # Everything is "as known at the end of D+1", stored on the origin day D (shift(-1)).
    K = pd.DataFrame({
        "m7": dm.rolling(7, min_periods=5).mean().shift(-1),
        "m30": dm.rolling(30, min_periods=20).mean().shift(-1),
        "m90": dm.rolling(90, min_periods=60).mean().shift(-1),
        "vol7": ds.rolling(7, min_periods=5).mean().shift(-1),
        "tom_mean": dm.shift(-1),
    })
    prof7 = P.rolling(7, min_periods=5).mean().shift(-1)   # mean price per hour of day over the last 7 days
    tom = P.shift(-1)                                       # tomorrow's prices (already published)
    return K, prof7, tom


def weather_features(w, j):
    """Hourly weather features from the forecast issued j days before each hour."""
    def piv(var):
        col = f"{var}_d{j}"
        return w.pivot(index="time_utc", columns="location", values=col) if col in w.columns else None

    def avg(t, sites):
        cols = [c for c in sites if c in t.columns]
        return t[cols].mean(axis=1) if cols else None

    out = pd.DataFrame(index=w["time_utc"].drop_duplicates().sort_values())
    wind80, wind120 = piv("wind_speed_80m"), piv("wind_speed_120m")
    if wind80 is not None:
        out["wind_dk"] = avg(wind80, DK_SITES)
        out["wind_de"] = avg(wind80, DE_SITES)          # northern Germany (one or three sites)
        out["wind_dk_24h"] = out["wind_dk"].rolling(24, min_periods=12).mean()
        out["wind_dk_72h"] = out["wind_dk"].rolling(72, min_periods=36).mean()
        out["wind_de_24h"] = out["wind_de"].rolling(24, min_periods=12).mean()
        for name, site in (("wind_nl", "netherlands"), ("wind_se", "sweden_south")):
            if site in wind80.columns:
                out[name] = wind80[site]
    if wind120 is not None:
        out["wind_offshore"] = wind120["horns_rev"]
    rad, temp, cloud = piv("shortwave_radiation"), piv("temperature_2m"), piv("cloud_cover")
    if rad is not None:
        out["rad_dk"] = avg(rad, DK_SITES)
        r_de = avg(rad, ["hamburg", "lower_saxony", "netherlands"])
        if r_de is not None:
            out["rad_de"] = r_de
    if temp is not None:
        out["temp_dk"] = avg(temp, DK_SITES)
        out["temp_de"] = temp["hamburg"]
        if "norway_south" in temp.columns:
            out["temp_no"] = temp["norway_south"]
    if cloud is not None:
        out["cloud_dk"] = avg(cloud, DK_SITES)
    return out


def _holidays():
    if holidays is None:
        return None
    return pd.to_datetime(list(holidays.country_holidays("DK", years=range(2021, 2031)).keys()))


def make_rows(price, wf_by_lead, targets, lead, tables=None):
    """Feature table for the target hours.

    targets: DataFrame with time_utc and y (y may be NaN for future hours)
    lead:    number of days between the origin day and each target day (int or one per row)
    """
    K, prof7, tom = tables if tables is not None else price_tables(price)
    t = targets[["time_utc", "y"]].reset_index(drop=True).copy()
    loc = pd.DatetimeIndex(t["time_utc"]).tz_convert(TZ)
    t["date"] = loc.tz_localize(None).normalize()
    t["hour"] = loc.hour
    t["dow"] = t["date"].dt.dayofweek
    t["month"] = t["date"].dt.month
    hol = _holidays()
    t["is_holiday"] = t["date"].isin(hol).astype(int) if hol is not None else 0
    # Days that are not public holidays but behave like them (Christmas Eve, New Year's Eve, the days in between)
    # and bridge days (a working day between a holiday/weekend and another holiday/weekend).
    m, dd = t["date"].dt.month, t["date"].dt.day
    t["is_xmas_eve"] = ((m == 12) & (dd == 24)).astype(int)
    t["is_nye"] = ((m == 12) & (dd == 31)).astype(int)
    t["xmas_period"] = (((m == 12) & (dd >= 24)) | ((m == 1) & (dd == 1))).astype(int)

    def off(dates):
        weekend = dates.dt.dayofweek >= 5
        return weekend | dates.isin(hol) if hol is not None else weekend

    one = pd.Timedelta(days=1)
    t["is_bridge"] = (off(t["date"] - one) & off(t["date"] + one) & ~off(t["date"])).astype(int)
    t["lag168"] = price.reindex(t["time_utc"] - 168 * HOUR).to_numpy()
    t["lead"] = lead
    origin = t["date"] - pd.to_timedelta(t["lead"], unit="D")
    for c in ("m7", "m30", "m90", "vol7", "tom_mean"):
        t[c] = K[c].reindex(origin).to_numpy()
    # Trend inputs: has the price level been moving, and how wild are the swings relative to the level?
    pos = lambda x: np.where(x > 0, x, np.nan)
    t["trend7_30"] = t["m7"] / pos(t["m30"].to_numpy()) - 1
    t["trend30_90"] = t["m30"] / pos(t["m90"].to_numpy()) - 1
    t["vol7_rel"] = t["vol7"] / pos(t["m7"].to_numpy())
    t["scale"] = np.maximum(t["m7"], SCALE_FLOOR)           # used by the 'ratio' target, never as an input
    idx, h = np.arange(len(t)), t["hour"].to_numpy()
    t["prof7_hour"] = prof7.reindex(origin).to_numpy()[idx, h]
    t["tom_hour"] = tom.reindex(origin).to_numpy()[idx, h]
    t["origin"] = origin
    parts = [g.merge(wf_by_lead[int(j)], left_on="time_utc", right_index=True, how="left")
             for j, g in t.groupby("lead")]
    return pd.concat(parts).sort_values("time_utc").reset_index(drop=True)


def training_rows(price, w):
    """All (origin day, target hour) pairs of the history, for leads 2 ... 7."""
    tables = price_tables(price)
    targets = pd.DataFrame({"time_utc": price.index, "y": price.to_numpy()})
    wf_by_lead = {j: weather_features(w, j) for j in LEADS}
    first_weather = w["time_utc"].min()
    parts = []
    for j in LEADS:
        r = make_rows(price, wf_by_lead, targets, j, tables)
        parts.append(r[r["time_utc"] >= first_weather + pd.Timedelta(days=3)])
    rows = pd.concat(parts, ignore_index=True)
    return rows[rows["m7"].notna() & rows["y"].notna()].reset_index(drop=True)


def feature_list(rows, trend=False):
    drop = {"time_utc", "y", "date", "origin", "scale"} | (set() if trend else set(TREND_FEATURES))
    return [c for c in rows.columns if c not in drop]


# ----------------------------------------------------------------------------- model
HGB_COMMON = dict(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=60, l2_regularization=2.0,
                  early_stopping=False, random_state=0)


def _xy(df, feats, mode="diff"):
    """mode 'diff': predict price - last 7-day mean. mode 'ratio': predict that difference as a share of the level,
    so that swings grow and shrink with the price level."""
    y = (df["y"] - df["m7"]).to_numpy(dtype=float)
    if mode == "ratio":
        y = y / df["scale"].to_numpy(dtype=float)
    return df[feats].to_numpy(dtype=float), y


def recency_weights(train, half_life_days):
    """Weight 1 for the newest row, 0.5 after `half_life_days`, and so on (None = all rows count the same)."""
    if not half_life_days:
        return None
    age = (train["time_utc"].max() - train["time_utc"]).dt.total_seconds().to_numpy() / 86400.0
    return 0.5 ** (age / half_life_days)


def fit_point(train, feats, iters, half_life_days=None, mode="diff"):
    """Gradient-boosted trees. Predicts the price minus the last 7-day average (or that as a share of the level)."""
    X, y = _xy(train, feats, mode)
    return HGB(loss="absolute_error", max_iter=iters, **HGB_COMMON).fit(X, y, sample_weight=recency_weights(train, half_life_days))


def fit_quant(train, feats, iters, q, half_life_days=None, mode="diff"):
    X, y = _xy(train, feats, mode)
    return HGB(loss="quantile", quantile=q, max_iter=max(iters // 2, 50), **HGB_COMMON).fit(
        X, y, sample_weight=recency_weights(train, half_life_days))


def predict(model, df, feats, mode="diff"):
    out = model.predict(df[feats].to_numpy(dtype=float))
    if mode == "ratio":
        out = out * df["scale"].to_numpy(dtype=float)
    return df["m7"].to_numpy(dtype=float) + out


def train_bundle(train, feats, iters, cal_days=90, level=0.85, half_life_days=None, mode="diff"):
    """Point model on all data; 10/90% models on older data; the band is then widened per lead
    (conformal calibration on the last `cal_days`) so that it covers about 80% of outcomes.
    (level 0.85 rather than 0.8 because market conditions drift a little.)"""
    cut = train["time_utc"].max() - pd.Timedelta(days=cal_days)
    main, cal = train[train["time_utc"] < cut], train[train["time_utc"] >= cut]
    point = fit_point(train, feats, iters, half_life_days, mode)
    lo, hi = fit_quant(main, feats, iters, 0.1, half_life_days, mode), fit_quant(main, feats, iters, 0.9, half_life_days, mode)
    lo_c, hi_c = predict(lo, cal, feats, mode), predict(hi, cal, feats, mode)
    yc = cal["y"].to_numpy(dtype=float)
    score = np.maximum(np.minimum(lo_c, hi_c) - yc, yc - np.maximum(lo_c, hi_c))
    corr = {int(j): float(np.quantile(score[(cal["lead"] == j).to_numpy()], level)) for j in cal["lead"].unique()}
    return {"point": point, "lo": lo, "hi": hi, "corr": corr, "feats": list(feats), "mode": mode}


def predict_bundle(b, df):
    """Returns pred, band_low, band_high (calibrated), band_low_raw, band_high_raw  (DKK/MWh)."""
    feats, mode = b["feats"], b.get("mode", "diff")
    pred = predict(b["point"], df, feats, mode)
    lo, hi = predict(b["lo"], df, feats, mode), predict(b["hi"], df, feats, mode)
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    q = df["lead"].map(b["corr"]).to_numpy(dtype=float)
    return pred, lo - q, hi + q, lo, hi


def fit_predict_calibrated(train, test, feats, iters, cal_days=90, half_life_days=None, mode="diff"):
    b = train_bundle(train, feats, iters, cal_days, half_life_days=half_life_days, mode=mode)
    pred, lo, hi, lo_raw, hi_raw = predict_bundle(b, test)
    return pred, lo_raw, hi_raw, lo, hi


# ----------------------------------------------------------------------------- live forecast
def forecast_week(bundle, price, w_now):
    """Forecast the six days after the last day with known prices.

    price: hourly DKK/MWh Series (UTC index) with the latest known prices (about 35+ days)
    w_now: long DataFrame (time_utc, location, <var>_d2 ...) with the CURRENT weather forecast
    """
    loc = pd.DatetimeIndex(price.index).tz_convert(TZ)
    counts = pd.Series(1, index=loc.tz_localize(None).normalize()).groupby(level=0).sum()
    last_day = counts[counts >= 23].index.max()
    origin = last_day - pd.Timedelta(days=1)
    end_utc = (last_day + pd.Timedelta(days=1)).tz_localize(TZ).tz_convert("UTC")
    price = price[price.index < end_utc]          # drop a partial last day, if any

    hours = []
    for k in range(2, 8):
        d = origin + pd.Timedelta(days=k)
        idx = pd.date_range(d.tz_localize(TZ), (d + pd.Timedelta(days=1)).tz_localize(TZ), freq="60min", inclusive="left")
        hours.append(idx.tz_convert("UTC"))
    targets = pd.DataFrame({"time_utc": hours[0].append(hours[1:]), "y": np.nan})
    tdate = pd.DatetimeIndex(targets["time_utc"]).tz_convert(TZ).tz_localize(None).normalize()
    leads = np.asarray((tdate - origin).days)

    wf = weather_features(w_now, 2)
    rows = make_rows(price, {j: wf for j in LEADS}, targets, leads)
    missing = [c for c in bundle["feats"] if c not in rows.columns]
    for c in missing:
        rows[c] = np.nan
    pred, lo, hi, _, _ = predict_bundle(bundle, rows)

    out = rows[["time_utc", "date", "lead", "prof7_hour"]].copy()
    out["pred"] = pred
    g = out.groupby("date")
    hybrid = g["pred"].transform("mean") + out["prof7_hour"] - g["prof7_hour"].transform("mean")
    out["hybrid"] = hybrid
    # Days 2-3: the model's own hourly shape. Later days: model level + the plain weekly hour profile
    # (this was better in the backtest).
    out["fc"] = np.where((out["lead"] >= 4) & hybrid.notna(), hybrid, out["pred"])
    shift = (out["fc"] - out["pred"]).to_numpy()
    out["lo"], out["hi"] = lo + shift, hi + shift
    wind_missing = float(rows["wind_dk"].isna().mean()) if "wind_dk" in rows else 1.0
    return {"forecast": out, "origin": origin, "last_known_day": last_day, "wind_missing": wind_missing,
            "missing_features": missing}
