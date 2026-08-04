"""
pages/3_🏟️_Team_View.py — Team-level rollup of the Hit-Probability model
===========================================================================
Reuses the SAME cached model as the Hit Probability page (common/model.py,
@st.cache_resource keyed on the train_years tuple) — if the Hit Probability
page already trained a model excluding the same held-out season selected
here, this page reuses it instantly instead of retraining. Aggregates
predictions by batting team for the held-out season, so a team can see
where its actual production over/under-shoots what the model expects from
its batted-ball quality alone (a simple, explainable proxy for "luck" vs.
"true talent" at the team level).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Robustly locate the repo root (the directory that contains `common/`)
# so `from common... import ...` works no matter where this page file
# actually ends up (app_pages/, repo root, etc.) — some GitHub upload
# flows flatten folder structure, which broke a hardcoded "two levels
# up" assumption here before.
_here = Path(__file__).resolve().parent
for _candidate in (_here, _here.parent, _here.parent.parent):
    if (_candidate / "common").is_dir():
        sys.path.insert(0, str(_candidate))
        break
else:
    sys.path.insert(0, str(_here.parent))  # best-effort fallback

from common.data_loader import load_years, derive_batter_team, ALL_COLUMNS, discover_available_years
from common.model import predict_df, train_xgb, train_years_excluding

# NOTE: st.set_page_config() is now called ONCE in Home.py (the
# st.navigation() entry point), not per-page.


st.markdown("""
<style>
.stApp { background: #0b0f17; }
.header-bar {
    background: linear-gradient(135deg, #111621 0%, #161d2c 100%);
    border: 1px solid #232c3d; border-radius: 12px;
    padding: 24px 30px; margin-bottom: 20px;
}
.header-bar h1 { color: #e2e8f0; margin: 0 0 6px 0; font-size: 1.6rem; }
.header-bar p  { color: #8892a4; margin: 0; font-size: .95rem; }
.info-box {
    background: #111621; border: 1px solid #232c3d; border-radius: 8px;
    padding: 10px 14px; color: #a8b3c4; font-size: .85rem; margin: 10px 0;
}
</style>
""", unsafe_allow_html=True)

TXT = {
    "English": dict(
        flag="🇺🇸",
        title="🏟️ Team View — Predicted vs. Actual by Team",
        desc="Same leave-one-season-out model as the Hit Probability page, aggregated by batting team for the season you hold out below.",
        sidebar_title="⚙️ Settings",
        locked_badge="🔁 Trains on every other available season, evaluates on the one you pick.",
        apply_year_label="🗓️ Held-out season",
        min_bip_label="Minimum batted balls per team",
        no_team_cols=(
            "⚠️ These parquet files don't include `home_team` / `away_team` / "
            "`inning_topbot`, so a batting team can't be derived. Re-run "
            "`fix_parquets.py` including those columns from the raw Statcast "
            "pull to enable this page."
        ),
        error_no_model="❌ Could not train the model — check the `is_hit` column in the training years.",
        chart_title="Actual BA vs. Predicted P(Hit) by team — {year} (held out from training)",
        y_title="Batting average / probability",
        actual_ba="Actual BA",
        pred_label="Predicted P(Hit) (model)",
        table_title="📋 Team table",
        col_team="Team", col_n="Batted balls", col_actual="Actual BA",
        col_pred="Predicted P(Hit)", col_xba="xBA", col_over="Actual − Predicted",
        caption="Positive 'Actual − Predicted' = team is out-performing what its batted-ball quality alone predicts (could be BABIP luck, park factors not in the model, baserunning/defense on the other side, etc. — not necessarily a repeatable skill).",
    ),
    "Polski": dict(
        flag="🇵🇱",
        title="🏟️ Widok drużynowy — Przewidywane vs. Rzeczywiste",
        desc="Ten sam model leave-one-season-out co na stronie Hit Probability, zagregowany po drużynie battującej dla sezonu, który wyłączysz poniżej.",
        sidebar_title="⚙️ Ustawienia",
        locked_badge="🔁 Trenuje się na wszystkich innych dostępnych sezonach, ocenia na wybranym.",
        apply_year_label="🗓️ Sezon wyłączony z treningu",
        min_bip_label="Minimalna liczba uderzeń na drużynę",
        no_team_cols=(
            "⚠️ Te pliki parquet nie zawierają kolumn `home_team` / `away_team` / "
            "`inning_topbot`, więc nie da się wyznaczyć drużyny battującej. "
            "Uruchom ponownie `fix_parquets.py`, dołączając te kolumny z surowego "
            "pobrania Statcast, żeby ta strona działała."
        ),
        error_no_model="❌ Nie udało się wytrenować modelu — sprawdź kolumnę `is_hit` w latach treningowych.",
        chart_title="Rzeczywiste BA vs. Przewidywane P(Hit) per drużyna — {year} (wyłączony z treningu)",
        y_title="Średnia uderzeń / prawdopodobieństwo",
        actual_ba="Rzeczywiste BA",
        pred_label="Przewidywane P(Hit) (model)",
        table_title="📋 Tabela drużyn",
        col_team="Drużyna", col_n="Liczba uderzeń", col_actual="Rzeczywiste BA",
        col_pred="Przewidywane P(Hit)", col_xba="xBA", col_over="Rzeczywiste − Przewidywane",
        caption="Dodatnie 'Rzeczywiste − Przewidywane' = drużyna radzi sobie lepiej niż wynikałoby to z samej jakości kontaktu z piłką (może to być szczęście BABIP, czynniki stadionowe spoza modelu, baserunning/obrona przeciwnika itd. — niekoniecznie powtarzalna umiejętność).",
    ),
}

with st.sidebar:
    lang_choice = st.selectbox("🌐 Language / Język", ["🇺🇸  English", "🇵🇱  Polski"])
    lang_key = lang_choice.split("  ", 1)[1]
T = TXT[lang_key]

st.markdown(f"""
<div class="header-bar">
    <h1>{T['title']}</h1>
    <p>{T['desc']}</p>
</div>
""", unsafe_allow_html=True)

available_years = discover_available_years()

with st.sidebar:
    st.markdown(f"## {T['sidebar_title']}")
    st.markdown(f'<div class="info-box">{T["locked_badge"]}</div>', unsafe_allow_html=True)
    if len(available_years) < 2:
        st.warning("Need at least 2 seasons of data (one to hold out, one to train on).")
        st.stop()
    apply_year = st.selectbox(T["apply_year_label"], options=sorted(available_years, reverse=True))
    min_bip = st.slider(T["min_bip_label"], 50, 2000, 200, step=50)

# ── Model: reuses the same @st.cache_resource entry as the Hit Probability
# page IF it already trained on the same held-out season — otherwise
# trains fresh here (leave-one-season-out: every year except apply_year). ─
train_years = train_years_excluding(apply_year, available_years)
with st.spinner("🤖 …"):
    model, auc_in, n_train = train_xgb(train_years)
if model is None:
    st.error(T["error_no_model"])
    st.stop()

# ── Data: full column set (incl. team columns) for the application year ──
with st.spinner("⏳ …"):
    df_all, missing = load_years((apply_year,), tuple(ALL_COLUMNS))
if df_all.empty:
    st.error(f"No data found for {apply_year}.")
    st.stop()

df_all = derive_batter_team(df_all)
if "batter_team" not in df_all.columns:
    st.warning(T["no_team_cols"])
    st.stop()

df_all["pred_prob"] = predict_df(model, df_all)

# ── Aggregate by team ──────────────────────────────────────────────────────
agg_cols = {"pred_prob": "mean"}
if "is_hit" in df_all.columns:
    agg_cols["is_hit"] = "mean"
if "estimated_ba_using_speedangle" in df_all.columns:
    agg_cols["estimated_ba_using_speedangle"] = "mean"

grp = (
    df_all.dropna(subset=["batter_team"])
    .groupby("batter_team")
    .agg(n=("pred_prob", "size"), **{k: (k, v) for k, v in agg_cols.items()})
    .reset_index()
)
grp = grp.rename(columns={
    "is_hit": "actual_ba",
    "estimated_ba_using_speedangle": "xba",
})
grp = grp[grp["n"] >= min_bip].copy()

if grp.empty:
    st.info("No teams meet the minimum batted-ball threshold — lower it in the sidebar.")
    st.stop()

if "actual_ba" in grp.columns:
    grp["over_perf"] = grp["actual_ba"] - grp["pred_prob"]
    grp = grp.sort_values("actual_ba", ascending=False)
else:
    grp = grp.sort_values("pred_prob", ascending=False)

# ── Chart: bars = actual BA, diamonds = model's predicted P(Hit) ──────────
fig = go.Figure()
if "actual_ba" in grp.columns:
    fig.add_trace(go.Bar(
        x=grp["batter_team"], y=grp["actual_ba"], name=T["actual_ba"],
        marker_color="#22d3ee", opacity=0.85,
    ))
fig.add_trace(go.Scatter(
    x=grp["batter_team"], y=grp["pred_prob"], name=T["pred_label"],
    mode="markers", marker=dict(color="#fb923c", size=10, symbol="diamond",
                                 line=dict(color="white", width=1)),
))
fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="#0b0f17", plot_bgcolor="#0b0f17",
    title=dict(text=T["chart_title"].format(year=apply_year), font=dict(size=14, color="#c9d1d9")),
    yaxis=dict(title=T["y_title"], gridcolor="#232c3d"),
    xaxis=dict(gridcolor="#232c3d"),
    legend=dict(orientation="h", y=1.1),
    height=460,
    margin=dict(t=70, b=40),
)
st.plotly_chart(fig, use_container_width=True)

# ── Table ──────────────────────────────────────────────────────────────────
st.markdown(f"### {T['table_title']}")
show = grp.rename(columns={
    "batter_team": T["col_team"], "n": T["col_n"],
    "actual_ba": T["col_actual"], "pred_prob": T["col_pred"],
    "xba": T["col_xba"], "over_perf": T["col_over"],
})
float_cols = [T["col_actual"], T["col_pred"], T["col_xba"], T["col_over"]]
fmt = {c: "{:.3f}" for c in float_cols if c in show.columns}
st.dataframe(show.style.format(fmt), use_container_width=True, height=420)

st.caption(T["caption"])
