"""Look up grid tariffs and national charges in Energinet's open DatahubPricelist.

Usage:  python find_tariffs.py            (searches for "dinel")
        python find_tariffs.py radius     (any part of a grid company's name)
Needs:  pip install requests pandas
"""
import json
import sys

import pandas as pd
import requests

URL = "https://api.energidataservice.dk/dataset/DatahubPricelist"
ENERGINET_GLN = "5790000432752"
name = sys.argv[1] if len(sys.argv) > 1 else "dinel"
today = pd.Timestamp.today().normalize()


def get(**params):
    r = requests.get(URL, params=params, timeout=90)
    r.raise_for_status()
    return r.json()["records"]


def runs(prices):
    """Compress 24 hourly prices (kr/kWh) into '00-06: 6.15, 06-17: ...' (øre/kWh)."""
    v = list(prices)
    if all(x is None for x in v[1:]):
        v = [v[0]] * 24
    out, start = [], 0
    for h in range(1, 25):
        if h == 24 or v[h] != v[start]:
            out.append(f"{start:02d}-{h:02d}: {v[start] * 100:.2f}")
            start = h
    return ", ".join(out)


def show(records, title):
    print(f"\n=== {title} ===  (øre/kWh, excluding VAT; multiply by 1.25 for VAT)")
    shown = 0
    for r in sorted(records, key=lambda r: (r["ChargeTypeCode"], r["ValidFrom"])):
        if r["ValidTo"] and pd.Timestamp(r["ValidTo"]) < today:
            continue  # already expired
        prices = [r[f"Price{i}"] for i in range(1, 25)]
        if prices[0] is None:
            continue
        print(f"- {r['Note']} [{r['ChargeTypeCode']}]  valid {r['ValidFrom'][:10]} -> {(r['ValidTo'] or 'open')[:10]}")
        print(f"    {runs(prices)}")
        shown += 1
    if not shown:
        print("(no current records found)")


# 1. Find the grid company and its GLN number
print(f"Searching for grid companies matching '{name}' ...")
rows = get(limit=0, columns="ChargeOwner,GLN_Number", filter=json.dumps({"ChargeType": ["D03"]}))
owners = pd.DataFrame(rows).drop_duplicates()
hits = owners[owners["ChargeOwner"].str.contains(name, case=False, na=False)]
if hits.empty:
    sys.exit("No grid company found. Try another part of the name.")
print(hits.to_string(index=False))

# 2. Its tariffs
for gln in hits["GLN_Number"].unique():
    recs = get(limit=0, filter=json.dumps({"GLN_Number": [gln], "ChargeType": ["D03"]}))
    show(recs, f"Grid tariffs, GLN {gln}")

# 3. National charges owned by Energinet: transmission tariff, system tariff, electricity tax
recs = get(limit=0, filter=json.dumps({"GLN_Number": [ENERGINET_GLN], "ChargeTypeCode": ["40000", "41000", "EA-001"]}))
show(recs, "Energinet / state charges")
