"""
Home.py — MLB Spray & Hit-Probability Dashboard (landing page)
================================================================
Run with:  streamlit run Home.py
Pages live in pages/ and share code in common/.
"""
import streamlit as st

st.set_page_config(
    page_title="MLB Analytics Dashboard",
    page_icon="⚾",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.stApp { background: #0b0f17; }
.header-bar {
    background: linear-gradient(135deg, #111621 0%, #161d2c 100%);
    border: 1px solid #232c3d; border-radius: 12px;
    padding: 28px 32px; margin-bottom: 24px;
}
.header-bar h1 { color: #e2e8f0; margin: 0 0 6px 0; font-size: 1.9rem; }
.header-bar p  { color: #8892a4; margin: 0; font-size: 1rem; }
.card {
    background: #111621; border: 1px solid #232c3d; border-radius: 10px;
    padding: 20px 22px; height: 100%;
}
.card h3 { color: #79b8ff; margin: 0 0 8px 0; font-size: 1.1rem; }
.card p  { color: #a8b3c4; font-size: .92rem; line-height: 1.5; }
.badge {
    display: inline-block; background: #16321f; color: #6ee7a0;
    border: 1px solid #245a34; border-radius: 6px; padding: 2px 10px;
    font-size: .78rem; margin-right: 6px;
}
.badge-warn {
    background: #331b12; color: #ffb17a; border: 1px solid #5a3520;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="header-bar">
    <h1>⚾ MLB Spray & Hit-Probability Dashboard</h1>
    <p>Statcast batted-ball analytics + a hit-probability model, validated out-of-sample — built as a portfolio piece for MLB front-office / analytics roles.</p>
</div>
""", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("""
    <div class="card">
        <h3>🗺️ Spray & Zone Analytics</h3>
        <p>Explore batted-ball spray angle, launch angle, and exit velocity by strike-zone location,
        pitch type, and count. Interactive zone grid, movement charts, and per-zone stat breakdowns.</p>
    </div>
    """, unsafe_allow_html=True)
    st.page_link("pages/1_🗺️_Spray_Zone_Analytics.py", label="Open Spray & Zone Analytics →", icon="🗺️")

with col2:
    st.markdown("""
    <div class="card">
        <h3>🎯 Hit Probability Model</h3>
        <p>XGBoost model predicting P(Hit) from exit velocity, launch angle, spray angle, and handedness.
        Trains on every other season and evaluates on whichever one you hold out — an honest out-of-sample read, for any season.</p>
    </div>
    """, unsafe_allow_html=True)
    st.page_link("pages/2_🎯_Hit_Probability_Model.py", label="Open Hit Probability Model →", icon="🎯")

with col3:
    st.markdown("""
    <div class="card">
        <h3>🏟️ Team View</h3>
        <p>Same model, aggregated by team: predicted vs. actual batting average, over/under-performers,
        and where each team's batted-ball profile stands relative to the league.</p>
    </div>
    """, unsafe_allow_html=True)
    st.page_link("pages/3_🏟️_Team_View.py", label="Open Team View →", icon="🏟️")

st.markdown("---")

st.markdown("### 📋 Model card")
mc1, mc2 = st.columns([1, 1])
with mc1:
    st.markdown("""
    <span class="badge">Leave-one-season-out validation</span>
    <span class="badge">Trains on every other season, evaluates on the one held out</span>
    <span class="badge-warn">No park factors</span>
    <span class="badge-warn">No defense positioning</span>
    """, unsafe_allow_html=True)
    st.markdown("""
**Features:** exit velocity, launch angle, spray angle, batter handedness
**Algorithm:** XGBoost classifier (150 trees, depth 5, `min_child_weight=20` + subsampling for regularization)
**Target:** `is_hit` (binary) on batted balls in play
    """)
with mc2:
    st.markdown("""
**Why leave-one-season-out instead of a fixed train/test split:**
letting the model train on the same season it's evaluated against (or on
one fixed split baked into the code) hides overfitting and only tells you
about generalization to *one* particular season. Instead, you pick any
season to hold out on the Hit Probability / Team View pages, and the model
automatically retrains on every other available season — the held-out
season is never in the training set, whichever one you choose. The
in-sample vs. held-out AUC gap shown on those pages is the honest
generalization signal, and you can check it works for more than just one
lucky year.

**Known limitations:** no pitcher-quality adjustment, no ballpark/altitude
factors, no batted-ball trajectory beyond EV/LA/spray (e.g. no bat-tracking
metrics), sample-based rather than full-season Statcast pull.
    """)

st.caption("Data: Baseball Savant / Statcast batted-ball events. Built with Streamlit, XGBoost, Plotly.")
