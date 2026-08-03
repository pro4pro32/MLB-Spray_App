# MLB Spray & Hit-Probability Dashboard

A Streamlit multipage app combining Statcast batted-ball spray/zone
analytics with an XGBoost hit-probability model, validated out-of-sample —
built as an analytics portfolio piece.

## Run locally
```bash
pip install -r requirements.txt
streamlit run Home.py
```
Put `statcast_raw_2015.parquet` … `statcast_raw_2025.parquet` in the repo
root (same folder as `Home.py`).

## Structure
```
Home.py                                  ← landing page, model card, nav
pages/
  1_🗺️_Spray_Zone_Analytics.py          ← spray angle / launch angle / zone explorer
  2_🎯_Hit_Probability_Model.py          ← XGBoost model, locked train window
  3_🏟️_Team_View.py                     ← same model, aggregated by team
common/
  data_loader.py                         ← one shared, cached Parquet loader
  model.py                               ← shared model training + locked TRAIN_YEARS
requirements.txt
.streamlit/config.toml
```
Streamlit's native multipage navigation (the `pages/` folder) handles the
sidebar switcher automatically — no custom routing needed. Each page keeps
its own `st.set_page_config()`; that's supported per-page in Streamlit, not
just once globally.

## Why the model uses leave-one-season-out validation
The original hit-probability app let a user pick *any* years — including
the season being displayed — for both training and evaluation in the same
control. If the current season is in the training set, the model has
already seen it, so "predicted vs. actual" for that season isn't a
generalization check, it's closer to re-reading its own notes.

`common/model.py` fixes this with **leave-one-season-out**: you pick one
season to hold out ("held-out season" selector on the Hit Probability and
Team View pages), and the model automatically trains on every *other*
available season. Pick 2025 as the held-out season and it trains on
2015–2024; pick 2023 instead and it trains on every available year except
2023 (2015–2022, 2024, 2025 — including years *after* 2023). Whichever
season you choose is always excluded from training, so the AUC reported on
it is a genuine out-of-sample number for that specific choice, not a
number that only holds for one fixed split baked into the code.

Two AUC numbers are shown side by side:
- **In-sample test AUC** — a 15% held-out split *within* the training
  data, standard sanity check on the fit.
- **Held-out season AUC** — computed on the full, unfiltered season that
  was excluded from training entirely. This is the honest generalization
  number, and the one worth citing in an interview. Try a few different
  held-out seasons — if the gap between the two numbers stays small across
  all of them, that's good evidence the model isn't overfitting to any one
  particular season.

## Shared caching across pages
`common/model.train_xgb(train_years)` and `common/data_loader.load_years(...)`
are both cached at the Streamlit session level. If the Hit Probability page
and Team View page have you hold out the *same* season, whichever page ran
first pays the training/loading cost and the other reuses the result
instantly. Picking a different held-out season on each page trains a
second model (this is expected — leave-one-out means a different training
set for each held-out season, unlike a single fixed split).

## Team View
Statcast doesn't ship a single "batting team" column, so
`common/data_loader.derive_batter_team()` derives it from `home_team` /
`away_team` / `inning_topbot` (the away team bats in the top of the inning,
the home team in the bottom). If your Parquet files don't include those
three columns, this page shows an explicit message telling you to add them
to `fix_parquets.py`'s column list rather than failing silently.

## Deploying to Streamlit Community Cloud
See the version bounds and rationale at the top of `requirements.txt` —
Cloud currently provisions new/rebuilt apps on Python 3.14, and several
packages (`pyarrow`, `numpy`, `scikit-learn`) only ship prebuilt wheels for
3.14 from specific versions onward. The pins here were verified directly
against PyPI's `cp314` wheel availability, not guessed.

## Known limitations / next steps
- No pitcher-quality, park-factor, or defensive-positioning features —
  the model is intentionally simple (EV, LA, spray, handedness) for
  interpretability; a natural next step is adding park factors before
  computing Team View over/under-performance, since some of that gap is
  currently just "plays in Coors Field."
- Team View's `derive_batter_team()` needs `home_team`/`away_team`/
  `inning_topbot` in the source Parquet files — regenerate them via
  `fix_parquets.py` if those columns aren't present yet.
- Consider reporting held-out AUC averaged across *all* possible held-out
  seasons (true leave-one-out cross-validation) rather than just the one
  currently selected, as an even stronger single "does this generalize"
  number for a model card — the per-season selector already lets you check
  this manually one season at a time.
