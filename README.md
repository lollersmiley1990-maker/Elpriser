# EV charging prices (Denmark)

Streamlit app: day-ahead spot prices for DK1/DK2 plus supplier add-on, grid transport and
state taxes, stacked like AURA's chart, with a finder for the cheapest charging window.

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository and push these files (keep the `.streamlit` folder).
2. Go to https://share.streamlit.io, sign in with GitHub and choose **Create app**.
3. Pick the repository, branch `main` and main file `app.py`, then **Deploy**.

## Tariffs
- By default the app reads DinEl's grid tariff (Nettarif C) and Energinet's transmission tariff,
  system tariff and the electricity tax from Energinet's open DatahubPricelist. One small request,
  kept for 24 hours, so winter/summer and the yearly change on 1 January update by themselves.
- If that fails (or "My own values" is chosen), the typed values in the sidebar are used.
  Their defaults in `app.py` are the 2027 winter rates; 2027 summer rates are not published yet.
- A different grid company: change `DINEL_GLN` (and `GRID_CODE` if needed) at the top of `app.py`.
  `find_tariffs.py` helps look up the GLN number and tariff codes.
- Data sources for spot prices: Energinet Energi Data Service (primary), elprisenligenu.dk (backup).
