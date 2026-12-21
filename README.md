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

## Things to update
- Grid tariffs (DinEl Tarif C) and the state/Energinet figure change every 1 January.
  Edit the defaults in the sidebar section of `app.py`.
- Data sources: Energinet Energi Data Service (primary), elprisenligenu.dk (backup).
