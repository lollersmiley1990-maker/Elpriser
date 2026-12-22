#!/usr/bin/env python3
"""Step 2 of the price forecast: first model, simple baselines and an honest backtest.

Question answered: standing on day D right after the day-ahead prices for D+1 are published
(about 13:00), how well can we forecast hourly prices for days D+2 ... D+7, and does it help
to pick a charging window with the model?

Inputs (from download_data.py):  data/prices_dk1.csv, data/weather_prevruns.csv
Run:     pip install scikit-learn holidays pandas numpy
         python backtest.py                 (a few minutes)
         python backtest.py --fast          (quicker, rougher)
Output:  printed report (please paste it back) and data/backtest_predictions.csv

What the model may use for a target hour on day D+j (this is what is known on day D):
  * all prices up to the end of D+1
  * the weather forecast for that hour issued j days earlier (the "previous runs" data)
  * calendar: hour, weekday, month, Danish public holidays
Nothing from the future is used. Each test period is predicted by a model trained only on
earlier hours.
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from sklearn.inspection import permutation_importance
except ImportError:
    sys.exit("Please run:  pip install scikit-learn holidays")

from fcore import (TZ, feature_list, fit_point, fit_predict_calibrated, holidays, load,  # noqa: E402
                   training_rows)

warnings.filterwarnings("ignore")


def backtest(rows, feats, test_from, step_months, trees):
    out = []
    end = rows["time_utc"].max()
    s = pd.Timestamp(test_from, tz="UTC")
    while s < end:
        e = s + pd.DateOffset(months=step_months)
        train = rows[rows["time_utc"] < s]
        test = rows[(rows["time_utc"] >= s) & (rows["time_utc"] < e)].copy()
        if len(test) and len(train) > 5000:
            print(f"  testing {s:%Y-%m-%d} -> {min(e, end):%Y-%m-%d}   (trained on {len(train):,} rows)")
            test["pred"], test["q10_raw"], test["q90_raw"], test["q10"], test["q90"] = \
                fit_predict_calibrated(train, test, feats, trees)
            out.append(test)
        s = e
    if not out:
        sys.exit("Not enough data for a backtest - tell me this message.")
    return pd.concat(out, ignore_index=True)


# ----------------------------------------------------------------------------- evaluation
def window_capture(df, col, n, group):
    """Pick the cheapest n-hour window per group by forecast `col`; return actual average prices.

    Returns sums so that results can be aggregated: chosen, best (oracle), average (any window).
    """
    chosen = best = avg = 0.0
    cnt = 0
    for _, g in df.groupby(group):
        g = g.sort_values("time_utc")
        t = g["time_utc"].to_numpy()
        a, f = g["y"].to_numpy(), g[col].to_numpy()
        if len(g) < n or np.isnan(f).any():
            continue
        ca, cf = np.concatenate([[0], np.cumsum(a)]), np.concatenate([[0], np.cumsum(f)])
        wa, wf = (ca[n:] - ca[:-n]) / n, (cf[n:] - cf[:-n]) / n
        ok = (t[n - 1:] - t[:len(t) - n + 1]) == np.timedelta64(n - 1, "h")
        if not ok.any():
            continue
        wa, wf = wa[ok], wf[ok]
        chosen += wa[np.argmin(wf)]
        best += wa.min()
        avg += wa.mean()
        cnt += 1
    return chosen, best, avg, cnt


def report(pred, n_hours, price):
    o = 10.0  # DKK/MWh -> oere/kWh (spot price, excluding VAT)
    pred = pred.copy()
    pred["b_flat"] = pred["m7"]
    pred["b_week"] = pred["lag168"]
    pred["b_prof"] = pred["prof7_hour"]
    # hybrid: the model's level for each day, but the hourly shape of the plain 7-day profile
    grp = pred.groupby(["origin", "date"])
    pred["hybrid"] = grp["pred"].transform("mean") + pred["prof7_hour"] - grp["prof7_hour"].transform("mean")
    print("\n" + "=" * 72 + "\nREPORT (please paste everything from here)\n" + "=" * 72)
    print(f"\nBacktest: {len(pred):,} hourly forecasts, {pred['time_utc'].min():%Y-%m-%d} -> {pred['time_utc'].max():%Y-%m-%d}")
    print("Errors are in oere/kWh, spot price excluding VAT. 'skill' = how much smaller the model's error is than the best baseline.")
    print("Baselines: week = same hour last week, prof = average of that hour over the last 7 days, flat = last 7-day average.\n")
    print("lead  hours   MAE model | week   prof   flat | skill | 10-90 band covers: raw -> calibrated (goal 80%)")
    for j, g in pred.groupby("lead"):
        mae = lambda c: np.nanmean(np.abs(g["y"] - g[c])) / o
        m, b = mae("pred"), {c: mae(c) for c in ("b_week", "b_prof", "b_flat")}
        cov = np.mean((g["y"] >= g["q10"]) & (g["y"] <= g["q90"]))
        raw = np.mean((g["y"] >= g["q10_raw"]) & (g["y"] <= g["q90_raw"]))
        width = np.mean(g["q90"] - g["q10"]) / o
        print(f" D+{j}  {len(g):6,}   {m:8.1f} | {b['b_week']:5.1f}  {b['b_prof']:5.1f}  {b['b_flat']:5.1f} | {1 - m / min(b.values()):5.0%} |"
              f"  {raw:4.0%} -> {cov:4.0%}   (band is {width:.0f} oere wide)")
    mean_abs = np.nanmean(np.abs(pred['y'] - pred['y'].mean())) / o
    print(f"\n(for scale: average price in the period {pred['y'].mean() / o:.0f}, typical swing around it {mean_abs:.0f})")

    print(f"\n--- Charging test: cheapest {n_hours}-hour window ---")
    print("Share of the possible saving captured (0% = no better than a random window, 100% = perfect hindsight).")
    print("A) inside one day, chosen with the forecast made j days before:")
    print("(hybrid = model's level for each day + the plain 7-day profile for the hourly shape)")
    print("lead   model  hybrid  week   prof   flat    avg price of chosen window (model) vs best vs random")
    for j, g in pred.groupby("lead"):
        res = {}
        for c in ("pred", "hybrid", "b_week", "b_prof", "b_flat"):
            res[c] = window_capture(g, c, n_hours, "date")
        cap = lambda r: (r[2] - r[0]) / (r[2] - r[1]) if r[2] > r[1] else np.nan
        ch, be, av, cnt = res["pred"]
        print(f" D+{j}  {cap(res['pred']):5.0%}  {cap(res['hybrid']):5.0%}  {cap(res['b_week']):5.0%}  {cap(res['b_prof']):5.0%}  {cap(res['b_flat']):5.0%}"
              f"      {ch / cnt / o:5.0f} vs {be / cnt / o:5.0f} vs {av / cnt / o:5.0f} oere/kWh")
    print("\nB) best window anywhere in D+2 ... D+7 (full week, origins with all 6 days):")
    full = pred.groupby("origin").filter(lambda g: g["lead"].nunique() == 6 and len(g) >= 140)
    res = {c: window_capture(full, c, n_hours, "origin") for c in ("pred", "hybrid", "b_week", "b_prof", "b_flat")}
    cap = lambda r: (r[2] - r[0]) / (r[2] - r[1]) if r[2] > r[1] else np.nan
    ch, be, av, cnt = res["pred"]
    print(f"  weeks tested: {cnt}")
    print(f"  captured:  model {cap(res['pred']):.0%}   hybrid {cap(res['hybrid']):.0%}   week {cap(res['b_week']):.0%}   prof {cap(res['b_prof']):.0%}   flat {cap(res['b_flat']):.0%}")
    print(f"  average price of the chosen window (model): {ch / cnt / o:.0f}  vs best possible {be / cnt / o:.0f}  vs random window {av / cnt / o:.0f} oere/kWh")
    rank_report(pred)
    horizon_test(pred, price, n_hours)


def horizon_test(pred, price, n_hours, o=10.0):
    """Does the forecast add anything to simply using tomorrow's known prices?"""
    loc = price.index.tz_convert(TZ)
    d1 = pd.DataFrame({"time_utc": price.index, "y": price.to_numpy(),
                       "origin": loc.tz_localize(None).normalize() - pd.Timedelta(days=1)})
    full = pred.groupby("origin").filter(lambda g: g["lead"].nunique() == 6 and len(g) >= 140)
    d1 = d1[d1["origin"].isin(full["origin"].unique())].copy()
    d1["lead"] = 1
    for c in ("pred", "hybrid", "b_prof"):
        d1[c] = d1["y"]                    # tomorrow's prices are already known, so no forecast is needed
    cols = ["time_utc", "origin", "lead", "y", "pred", "hybrid", "b_prof"]
    print(f"\nD) Does the forecast beat 'just use tomorrow's known prices'? ({n_hours}-hour window)")
    print("   Average actual price of the window chosen, if the car can wait up to H days (oere/kWh, spot excl. VAT):")
    print("   wait up to | tomorrow only | model | hybrid | prof | perfect hindsight | model saves vs tomorrow-only")
    base = None
    for H in (1, 3, 5, 7):
        ext = pd.concat([d1[cols], full[full["lead"] <= H][cols]], ignore_index=True)
        res = {c: window_capture(ext, c, n_hours, "origin") for c in ("pred", "hybrid", "b_prof")}
        ch, be, av, cnt = res["pred"]
        if H == 1:
            base = ch / cnt / o
            continue
        m, h, p = (res[c][0] / res[c][3] / o for c in ("pred", "hybrid", "b_prof"))
        print(f"   D+{H}        |     {base:5.1f}     | {m:5.1f} | {h:5.1f}  | {p:5.1f} |       {be / cnt / o:5.1f}       |"
              f"   {base - m:+5.1f} oere/kWh ({(base - m) / base:+.0%})")


def rank_report(pred, o=10.0):
    """How well does the forecast rank the six days D+2 ... D+7 from cheapest to most expensive?"""
    g = pred.groupby(["origin", "date"]).agg(y=("y", "mean"), pred=("pred", "mean"), b_week=("lag168", "mean"),
                                             b_prof=("prof7_hour", "mean"), n=("y", "size")).reset_index()
    g = g[g["n"] >= 20]
    names = {"pred": "model", "b_week": "week", "b_prof": "prof"}
    st = {c: dict(sp=[], top1=0, top2=0, pick=0.0) for c in names}
    best = avg = 0.0
    n_or = 0
    for _, h in g.groupby("origin"):
        if len(h) < 6:
            continue
        act = h["y"].to_numpy()
        if any(h[c].isna().any() for c in names):
            continue
        n_or += 1
        best += act.min()
        avg += act.mean()
        for c in names:
            f = h[c].to_numpy()
            i = int(np.argmin(f))
            st[c]["sp"].append(pd.Series(f).rank().corr(pd.Series(act).rank()))
            st[c]["top1"] += i == int(np.argmin(act))
            st[c]["top2"] += i in set(np.argsort(act)[:2])
            st[c]["pick"] += act[i]
    print("\nC) Ranking the days D+2 ... D+7 by daily average price (does it find the cheap day?):")
    print(f"  weeks tested: {n_or}   (random guessing finds the cheapest day 17% of the time, one of the two cheapest 33%)")
    print("            rank correlation | cheapest day found | one of two cheapest | average price of the day it picks")
    for c, label in names.items():
        r = st[c]
        print(f"  {label:6s}        {np.nanmean(r['sp']):5.2f}        |       {r['top1'] / n_or:4.0%}         |        {r['top2'] / n_or:4.0%}         |"
              f"  {r['pick'] / n_or / o:5.0f} oere/kWh")
    print(f"  (best day in hindsight: {best / n_or / o:.0f}, an average day: {avg / n_or / o:.0f} oere/kWh)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parent / "data"))
    ap.add_argument("--test-from", default="2025-01-01")
    ap.add_argument("--step-months", type=int, default=3)
    ap.add_argument("--trees", type=int, default=300, help="boosting rounds")
    ap.add_argument("--hours", type=int, default=6, help="length of the charging window to test")
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    if a.fast:
        a.trees, a.step_months = 120, 6
    data_dir = Path(a.data_dir)

    price, w = load(data_dir)
    print(f"Prices: {len(price):,} hours. Weather: {len(w):,} rows.")
    if holidays is None:
        print("Note: 'holidays' is not installed (pip install holidays), so public holidays are ignored.")

    # Weather gaps: where are the missing forecasts?
    print("\nWeather gaps (share of missing values for wind at 80 m, per lead):")
    for k in (1, 3, 5, 7):
        col = f"wind_speed_80m_d{k}"
        if col in w:
            by = w.groupby(w["time_utc"].dt.strftime("%Y-%m"))[col].apply(lambda s: s.isna().mean())
            bad = by[by > 0.05]
            print(f"  d{k}: overall {w[col].isna().mean():.1%}; months above 5%: " +
                  (", ".join(f"{m} ({v:.0%})" for m, v in bad.items()) or "none"))

    rows = training_rows(price, w)
    feats = feature_list(rows)
    print(f"\nTraining table: {len(rows):,} rows ({rows['time_utc'].min():%Y-%m-%d} -> {rows['time_utc'].max():%Y-%m-%d}), "
          f"{len(feats)} features:\n  " + ", ".join(feats))

    print("\nWalk-forward backtest (each period predicted by a model trained only on earlier hours):")
    pred = backtest(rows, feats, a.test_from, a.step_months, a.trees)
    pred.to_csv(data_dir / "backtest_predictions.csv", index=False)
    report(pred, a.hours, price)

    print("\nMost important inputs (how much the error grows when an input is scrambled, in oere/kWh;")
    print("measured on the last 90 days by a model that has not seen them):")
    cut = rows["time_utc"].max() - pd.Timedelta(days=90)
    tr, te = rows[rows["time_utc"] < cut], rows[rows["time_utc"] >= cut]
    te = te.sample(min(len(te), 15000), random_state=0)
    m = fit_point(tr, feats, a.trees)
    Xte, yte = te[feats].to_numpy(dtype=float), (te["y"] - te["m7"]).to_numpy(dtype=float)
    imp = permutation_importance(m, Xte, yte, scoring="neg_mean_absolute_error", n_repeats=3, random_state=0)
    ser = pd.Series(imp.importances_mean / 10.0, index=feats).sort_values(ascending=False).head(12)
    for name, v in ser.items():
        print(f"  {name:16s} +{v:5.2f}")


if __name__ == "__main__":
    main()
