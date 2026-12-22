#!/usr/bin/env python3
"""Train the final forecast model on all downloaded data and save it for the app.

Run:     python train_final.py            (about a minute)
Output:  model.joblib   -> copy it into the forecast/ folder of the app's GitHub repository.
Re-run now and then (e.g. monthly): first `python download_data.py`, then this script.
"""
import argparse
import sys
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from fcore import feature_list, fit_point, load, predict, train_bundle, training_rows

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(HERE / "data"))
    ap.add_argument("--out", default=str(HERE / "model.joblib"))
    ap.add_argument("--trees", type=int, default=300)
    a = ap.parse_args()

    price, w = load(Path(a.data_dir))
    rows = training_rows(price, w)
    rows = rows[rows["time_utc"] <= w["time_utc"].max()]        # only hours that have weather data
    feats = feature_list(rows)
    print(f"Training on {len(rows):,} rows, {rows['time_utc'].min():%Y-%m-%d} -> {rows['time_utc'].max():%Y-%m-%d}, {len(feats)} features")

    bundle = train_bundle(rows, feats, a.trees)
    bundle["meta"] = {
        "trained_until": f"{rows['time_utc'].max():%Y-%m-%d}",
        "created": date.today().isoformat(),
        "n_rows": int(len(rows)),
        "sklearn": sklearn.__version__,
    }
    joblib.dump(bundle, a.out, compress=3)
    size = Path(a.out).stat().st_size / 1e6
    print(f"\nSaved {a.out} ({size:.1f} MB), scikit-learn {sklearn.__version__}")
    print("Band widening per forecast day (oere/kWh):", {f"D+{j}": round(v / 10, 1) for j, v in sorted(bundle["corr"].items())})

    # Sanity check on the last 90 days (these rows were part of the training, so this is optimistic)
    last = rows[rows["time_utc"] >= rows["time_utc"].max() - pd.Timedelta(days=90)]
    err = np.abs(last["y"].to_numpy() - predict(bundle["point"], last, feats)) / 10
    print(f"Error on the last 90 days (seen in training, so optimistic): {err.mean():.1f} oere/kWh")
    print(f"\nscikit-learn version must match in the app: put 'scikit-learn=={sklearn.__version__}' in requirements.txt")


if __name__ == "__main__":
    sys.exit(main())
