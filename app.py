import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

st.set_page_config(
    page_title="Post-Harvest Loss Decision Support For Uganda District Agriculture Officers",
    page_icon="🌾",
    layout="wide"
)

ACCESS_NOS = "B35465"

@st.cache_resource
def load_artifacts():
    df_clean = pd.read_csv(f"{ACCESS_NOS}_clean.csv")
    df_hybrid = pd.read_csv(f"{ACCESS_NOS}_hybrid_features.csv")
    df_text = pd.read_csv(f"{ACCESS_NOS}_text.csv")
    stat_model = joblib.load(f"{ACCESS_NOS}_Stat_model.pkl")
    ml_model = joblib.load(f"{ACCESS_NOS}_ML_model.pkl")
    return df_clean, df_hybrid, df_text, stat_model, ml_model

df_clean, df_hybrid, df_text, stat_model, ml_model = load_artifacts()

# --- HEADER & POLICY CONTEXT ---
st.title("🌾 Post-Harvest Crop Loss Risk & Extension Decision Support")
st.markdown(
    "**Target Stakeholder:** District Agriculture Officer (DAO), Uganda | "
    "**Policy Alignment:** UN SDG 1 (No Poverty), SDG 8 (Decent Work & Economic Growth), & Uganda NDP IV Agro-Industrialization"
)
st.divider()

# --- SIDEBAR: SCENARIO CONFIGURATION ---
st.sidebar.header("📋 District Extension Scenario")

commodity_group = st.sidebar.selectbox(
    "Commodity Group",
    options=["Cereals", "Pulses_Oilseeds", "Roots_Tubers", "Horticulture_Other"],
    index=0
)

stage_choice = st.sidebar.radio(
    "Supply-Chain Node",
    options=["On-Farm / Harvest", "Post-Harvest (Storage, Transport, Processing, Market)"],
    index=1
)
is_post_harvest = 1 if "Post-Harvest" in stage_choice else 0
food_supply_stage = "Storage" if is_post_harvest == 1 else "Harvest"

activity_options = [
    "Storage", "Drying", "Harvesting", "Transportation", "Shelling, threshing",
    "Milling", "Sorting, grading", "Handling", "Packaging", "Other_Activity"
]
activity_clean = st.sidebar.selectbox("Specific Handling Activity", options=activity_options, index=0)

region_choice = st.sidebar.radio(
    "Geographic Benchmark",
    options=["Uganda (District Target)", "East Africa Regional Benchmark"],
    index=0
)
is_uganda = 1 if "Uganda" in region_choice else 0
country = "Uganda" if is_uganda == 1 else "Kenya"

forecast_year = st.sidebar.slider("Planning Year", min_value=2015, max_value=2030, value=2026)
year_centered = forecast_year - 2015

method_clean = st.sidebar.selectbox(
    "Benchmark Measurement Basis",
    options=["Survey", "Controlled Experiment", "Literature Review", "Modelled Estimates", "Other_Method"],
    index=0,
    help="Field Surveys and Controlled Experiments reflect measured physical losses; Modelled Estimates often understate true spoilage."
)

# --- PREDICTION ENGINE ---
input_row = pd.DataFrame([{
    "commodity_group": commodity_group,
    "food_supply_stage": food_supply_stage,
    "activity_clean": activity_clean,
    "country": country,
    "method_clean": method_clean,
    "is_post_harvest_stage": is_post_harvest,
    "is_uganda": is_uganda,
    "year_centered": year_centered
}])

# 1. Machine Learning Point Prediction (Tuned Random Forest)
ml_pred = float(np.clip(ml_model.predict(input_row)[0], 0.01, 100.0))

# 2. Statistical Gamma GLM Prediction + 95% CI & 95% Prediction Interval
stat_summary = stat_model.get_prediction(input_row).summary_frame(alpha=0.05)
stat_mean = float(stat_summary["mean"].iloc[0])
ci_low = float(stat_summary["mean_ci_lower"].iloc[0])
ci_high = float(stat_summary["mean_ci_upper"].iloc[0])

shape_k = 1.0 / stat_model.scale
pi_low = float(stats.gamma.ppf(0.025, a=shape_k, scale=stat_mean / shape_k))
pi_high = float(stats.gamma.ppf(0.975, a=shape_k, scale=stat_mean / shape_k))

# --- TOP KPI CARDS ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("ML Expected Loss (Tuned RF)", f"{ml_pred:.2f}%")
col2.metric("Gamma GLM Expected Loss", f"{stat_mean:.2f}%", f"95% CI: [{ci_low:.2f}%, {ci_high:.2f}%]")
col3.metric("95% Batch Spoilage Range (PI)", f"{pi_low:.1f}% – {pi_high:.1f}%")

risk_tier = "HIGH PRIORITY" if max(ml_pred, stat_mean) >= 8.0 else ("MODERATE RISK" if max(ml_pred, stat_mean) >= 4.0 else "BASELINE / LOW")
col4.metric("Extension Risk Tier", risk_tier)

# --- STAKEHOLDER POLICY GUIDANCE & LITERATURE RECOMMENDATIONS ---
st.subheader("🎯 Actionable Extension & NDP IV Investment Guidance")

interventions = {
    "Cereals": (
        "**Recommended Interventions (NMF Topic: Hermetic & PICS Grain Storage / Rice Milling):**\n"
        "- Distribute **hermetic PICS storage bags** and moisture meters to parish farmer cooperatives to eliminate weevil and aflatoxin buildup.\n"
        "- Subsidize raised drying tarpaulins and community solar/mechanical dryers prior to storage."
    ),
    "Pulses_Oilseeds": (
        "**Recommended Interventions (High Net Solution Index `+0.026`):**\n"
        "- Deploy triple-layer **hermetic bags** immediately after threshing/drying to prevent bruchid beetle infestation in beans and groundnuts.\n"
        "- Establish village bulking centers with standardized moisture testing before trader off-take."
    ),
    "Roots_Tubers": (
        "**Recommended Interventions (NMF Topic: Cassava PPD & Processing):**\n"
        "- Because cassava suffers rapid **Post-Harvest Physiological Deterioration (PPD)** within 24–72 hours (`+30.1%` post-harvest interaction jump), co-locate mobile chipping, grating, and solar-drying units at parish aggregation points.\n"
        "- Promote high-quality cassava flour (HQCF) and waxed/cooled fresh-root transport."
    ),
    "Horticulture_Other": (
        "**Recommended Interventions (NMF Topic: Horticultural Value Chains):**\n"
        "- Replace woven poly-sacks with **reusable ventilated plastic crates** during transport to prevent mechanical crushing.\n"
        "- Prioritize zero-energy brick cooling chambers (ZECC) and solar cold-storage hubs at rural collection markets."
    )
}

left_panel, right_panel = st.columns([1.2, 1])
with left_panel:
    st.info(interventions[commodity_group])
    st.caption(
        "Analytical Note: Uganda's raw historical average (2.99%) reflects cereal-heavy reporting (99% of Ugandan FAO records). "
        "When benchmarking on field Surveys rather than Modelled Estimates, expected losses rise substantially across perishable value chains."
    )

with right_panel:
    st.markdown("**Empirical Benchmark Distribution by Commodity Group**")
    grp_stats = (
        df_clean.groupby("commodity_group")["loss_percentage"]
        .agg(Records="count", Mean_Loss="mean", Median_Loss="median")
        .round(2)
    )
    st.dataframe(grp_stats, use_container_width=True)

# --- EVIDENCE EXPLORER FROM OPENALEX CORPUS ---
st.subheader("📚 Peer-Reviewed Literature Evidence (OpenAlex Corpus, N = 605)")
key_map = {
    "Cereals": ["Maize", "Rice", "Sorghum", "Millet", "Wheat", "Grain"],
    "Pulses_Oilseeds": ["Beans"],
    "Roots_Tubers": ["Cassava", "Potatoes"],
    "Horticulture_Other": ["Tomatoes", "Bananas"]
}
matched_docs = df_text[df_text["commodity_key"].isin(key_map[commodity_group])][["commodity_key", "year", "title"]].head(6)
st.dataframe(matched_docs, use_container_width=True, hide_index=True)