# ============================================================
# GREENCAMPUS — PHASE 5: INSIGHT REPORT GENERATOR
# ============================================================
# Generates a clean Markdown report from all outputs.
# Output: outputs/GreenCampus_Insight_Report.md
# ============================================================

import pandas as pd
import json
from datetime import datetime

# ── LOAD OUTPUTS ─────────────────────────────────────────────
df      = pd.read_csv("outputs/processed_data.csv")
scores  = pd.read_csv("outputs/energy_scores.csv", index_col=0)
anom    = pd.read_csv("outputs/anomalies_clean.csv")
savings = pd.read_csv("outputs/cost_savings_report.csv")
model_r = pd.read_csv("outputs/model_results.csv")

with open("outputs/recommendations.json") as f:
    recs = json.load(f)

# ── COMPUTE KEY NUMBERS ──────────────────────────────────────
total_kwh     = df["Consumption_kWh"].sum()
total_cost    = total_kwh * 7.5
total_co2     = total_kwh * 0.82 / 1000
total_saving  = savings["Annual_Saving_INR"].sum()
saved_co2     = recs["co2_saved_tonnes"]
trees         = recs["trees_equivalent"]

rf_r2     = model_r[model_r["Metric"]=="R²"]["Value"].values[0]
rf_mae    = model_r[model_r["Metric"]=="MAE (kWh)"]["Value"].values[0]
iso_f1    = model_r[model_r["Metric"]=="F1"]["Value"].values[0]
iso_prec  = model_r[model_r["Metric"]=="Precision"]["Value"].values[0]
iso_rec   = model_r[model_r["Metric"]=="Recall"]["Value"].values[0]

top_worst = scores.sort_values("Energy_Score").head(3).index.tolist()
top_best  = scores.sort_values("Energy_Score", ascending=False).head(3).index.tolist()

# ── BUILD REPORT ─────────────────────────────────────────────
date_str = datetime.now().strftime("%B %d, %Y")
lines = []

def h(n, text):  lines.append(f"\n{'#'*n} {text}\n")
def p(text):     lines.append(f"{text}\n")
def hr():        lines.append("---\n")
def table(df_t): lines.append(df_t.to_markdown(index=False) + "\n")

# ── COVER ────────────────────────────────────────────────────
lines.append("# GreenCampus — Smart Campus Energy Intelligence\n")
lines.append(f"**Date:** {date_str}  \n")
lines.append("**Prepared for:** NoQs × IIT Roorkee MidPrep 2026  \n")
lines.append("**Team:** GreenCampus  \n")
hr()

# ── EXECUTIVE SUMMARY ────────────────────────────────────────
h(2, "Executive Summary")
p(
    f"GreenCampus is a data-driven energy intelligence system built for IIT Roorkee campus. "
    f"Analysing **{total_kwh:,.0f} kWh** of electricity consumption across **{df['Building'].nunique()} buildings** "
    f"over a full year, the system identifies inefficiencies, detects anomalies in real time, "
    f"and recommends actionable improvements."
)
p(
    f"**Key finding:** ₹{total_saving:,} can be saved annually — equivalent to "
    f"**{saved_co2:.1f} tonnes of CO₂** and planting **{trees:,} trees**."
)

# ── DATA PIPELINE ────────────────────────────────────────────
hr()
h(2, "1. Data Pipeline")
h(3, "Dataset overview")

overview = pd.DataFrame({
    "Item": ["Total records","Buildings","Building types","Date range",
             "Anomaly rate","Total kWh","Total cost (₹)","Total CO₂ (tonnes)"],
    "Value": [
        f"{len(df):,}",
        str(df['Building'].nunique()),
        ", ".join(df['Building_Type'].unique()),
        f"Jan 2025 – Dec 2025",
        f"{df['Is_Anomaly'].mean()*100:.1f}%",
        f"{total_kwh:,.0f}",
        f"₹{total_cost:,.0f}",
        f"{total_co2:,.1f}",
    ]
})
table(overview)

h(3, "Feature engineering")
p("The following features were engineered from raw timestamps and merged from the Building Reference sheet:")
features_list = [
    ("Time features", "Hour, DayOfWeek, IsWeekend, WeekOfYear, Quarter"),
    ("Peak flags",    "IsPeakHour (8–10am, 6–9pm weekdays), IsOffPeak (11pm–5am)"),
    ("Lag features",  "Lag_1h, Lag_3h, Lag_24h consumption (per building)"),
    ("Rolling stats", "Rolling_24h_Mean, Deviation_From_Mean"),
    ("Building meta", "Base_Load_kW, Age_Encoding (New=0, Mid=1, Old=2)"),
    ("Encoding",      "Building_Type one-hot, Building label-encoded ID"),
]
for name, desc in features_list:
    lines.append(f"- **{name}:** {desc}\n")

# ── ML MODELS ────────────────────────────────────────────────
hr()
h(2, "2. Machine Learning Models")
h(3, "Model A — Consumption Forecast (Random Forest Regressor)")
p(
    f"Trained on January–October data (80%) and tested on November–December (20%). "
    f"The model predicts next-hour electricity consumption per building."
)
metrics_a = pd.DataFrame({
    "Metric": ["MAE (kWh)", "RMSE (kWh)", "R² Score"],
    "Value":  [rf_mae, model_r[model_r["Metric"]=="RMSE (kWh)"]["Value"].values[0], rf_r2],
    "Interpretation": [
        "Average prediction error",
        "Root mean squared error",
        "Variance explained by model (1.0 = perfect)"
    ]
})
table(metrics_a)
p(
    f"With R² = **{rf_r2:.4f}** the model explains the vast majority of variance in consumption. "
    f"Top features: `Lag_1h`, `Rolling_24h_Mean`, `Hour`, `Building_ID`, `Is_Vacation`."
)

h(3, "Model B — Anomaly Detection (Isolation Forest)")
p(
    "An Isolation Forest trained on normal operation rows. Contamination parameter "
    "set to the real anomaly proportion in the dataset."
)
metrics_b = pd.DataFrame({
    "Metric": ["Precision", "Recall", "F1 Score"],
    "Value":  [iso_prec, iso_rec, iso_f1],
})
table(metrics_b)
p(
    "A supervised Random Forest classifier was also trained on labelled anomaly types "
    "(Faulty Equipment / Meter Error / Unauthorized Usage) to categorise detected events."
)

# ── RECOMMENDATIONS (with Payback Periods) ───────────────────
hr()
h(2, "3. Recommendations & Financial Intelligence")

# Load enriched savings (with payback) if available, else fall back
import os as _os
if _os.path.exists("outputs/cost_savings_enriched.csv"):
    savings_roi = pd.read_csv("outputs/cost_savings_enriched.csv")
else:
    savings_roi = savings.copy()
    savings_roi["Implementation_Cost_INR"] = 0
    savings_roi["Payback_Years"] = "N/A"
    savings_roi["ROI_pct"] = "N/A"

for i, r in savings_roi.iterrows():
    h(3, f"R{i+1}. {r['Category']}")
    p(f"**Annual saving:** ₹{r['Annual_Saving_INR']:,}")
    if "Implementation_Cost_INR" in r and r["Implementation_Cost_INR"] > 0:
        p(f"**Implementation cost:** ₹{int(r['Implementation_Cost_INR']):,}  |  "
          f"**Payback period:** {r['Payback_Years']} years")
    p(f"**Note:** {r['Notes']}")
    p(f"**Action:** {r['Action']}")

# Payback period summary table
h(3, "Payback Period Summary")
if "Payback_Years" in savings_roi.columns:
    payback_table = savings_roi[["Category","Annual_Saving_INR","Implementation_Cost_INR","Payback_Years"]].copy()
    payback_table.columns = ["Initiative","Annual Saving (₹)","Capex (₹)","Payback (years)"]
    table(payback_table)

# ── ENERGY SCORES ─────────────────────────────────────────────
hr()
h(2, "4. Building Energy Scorecard")
p(
    "Each building is scored 0–100 using the physics-based deduction model: "
    "`Score = 100 − (0.35·Peak_norm + 0.40·Anomaly_norm + 0.25·Efficiency_deviation_norm)`. "
    "Higher = more energy efficient."
)
score_table = scores[["Energy_Score","Grade","Waste_Ratio","Anomaly_Rate"]].reset_index()
score_table.columns = ["Building","Score","Grade","Waste Ratio","Anomaly Rate"]
score_table["Score"] = score_table["Score"].round(1)
score_table["Waste Ratio"] = score_table["Waste Ratio"].round(3)
score_table["Anomaly Rate"] = score_table["Anomaly Rate"].round(4)
table(score_table.sort_values("Score", ascending=False))

p(f"**Top performers:** {', '.join(top_best)}")
p(f"**Needs attention:** {', '.join(top_worst)} — priority for maintenance and upgrades.")

# Weekend Efficiency Ratio section
h(3, "Weekend Efficiency Ratio — Lecture Hall Audit")
if _os.path.exists("outputs/weekend_efficiency.csv"):
    wer = pd.read_csv("outputs/weekend_efficiency.csv")
    lec_wer = wer[wer["Building_Type"].isin(["Lecture_Hall", "Lecture Hall"])].copy()
    if len(lec_wer) > 0:
        lec_wer_out = lec_wer[["Building","Weekend_Efficiency_Ratio","Status"]].copy()
        lec_wer_out["Weekend_Efficiency_Ratio"] = lec_wer_out["Weekend_Efficiency_Ratio"].round(3)
        table(lec_wer_out)
        flagged_count = lec_wer["Flag"].sum() if "Flag" in lec_wer.columns else 0
        p(f"⚠️ **{flagged_count} lecture hall(s)** show insufficient weekend load reduction "
          f"(ratio > 0.30, meaning <70% drop). Automated HVAC/lighting shutoff recommended "
          f"for Saturday–Sunday 10am–6pm.")
    else:
        p("No lecture hall weekend efficiency data available.")
else:
    p("Run `recommendation.py` to generate weekend efficiency data.")

# ── COST & CO2 SUMMARY (with Burn Rate) ───────────────────────
hr()
h(2, "5. Cost & CO₂ Impact Summary")

impact = pd.DataFrame({
    "Category":     [r["Category"]  for r in recs["savings_breakdown"]],
    "Annual (₹)":   [f"₹{r['Annual_Saving_INR']:,}" for r in recs["savings_breakdown"]],
})
table(impact)

lines.append(f"\n**TOTAL ANNUAL SAVING: ₹{total_saving:,}**\n\n")
p(f"- CO₂ reduction: **{saved_co2:.1f} tonnes/year** (10% consumption reduction scenario)")
p(f"- Equivalent to planting **{trees:,} trees**")
p(f"- CO₂ factor: **0.82 kg CO₂/kWh** — Standard Indian Grid Emission Factor (CEA 2024)")
p(f"- Tariff used: ₹7.5/kWh (institutional HT rate)")

# Real-time Leakage Burn Rate
h(3, "Real-Time Leakage Burn Rate (Active Anomalies)")
p(
    "The **Burn Rate** quantifies the financial cost of unresolved anomalies per hour, "
    "enabling maintenance teams to prioritise interventions."
)
total_hours = len(df) / df["Building"].nunique() if df["Building"].nunique() > 0 else 8760
anom_burn_rows = []
for atype, grp in anom.groupby("Anomaly_Type"):
    total_excess = grp["Excess_Cost_INR"].sum()
    burn_rate    = total_excess / total_hours
    anom_burn_rows.append({
        "Anomaly Type":     atype,
        "Total Excess (₹)": f"₹{total_excess:,.0f}",
        "Burn Rate (₹/hr)": f"₹{burn_rate:,.2f}",
        "Active Events":    len(grp),
    })
if anom_burn_rows:
    table(pd.DataFrame(anom_burn_rows))
    overall_burn = anom["Excess_Cost_INR"].sum() / total_hours
    p(f"**Combined anomaly burn rate: ₹{overall_burn:,.2f}/hour** "
      f"(≈ ₹{overall_burn*24:,.0f}/day). Every hour of delayed maintenance compounds losses.")

# ── STARTUP POTENTIAL ──────────────────────────────────────────
hr()
h(2, "6. Startup / SaaS Potential")
p(
    "GreenCampus can be packaged as a multi-tenant SaaS platform for universities across India:"
)
saas_points = [
    "Plug-and-play Excel / CSV data ingestion (no IoT hardware required to start)",
    "Per-campus dashboard with white-label branding",
    "API for integration with smart meters and IoT sensors",
    "Subscription model: ₹50K–₹2L/year per campus",
    "Target market: 900+ universities in India with rising energy costs",
]
for pt in saas_points:
    lines.append(f"- {pt}\n")

# ── DEMO VIDEO SCRIPT ──────────────────────────────────────────
hr()
h(2, "7. Demo Video Script (4–6 min)")
script = [
    ("0:00–0:45", "Problem",
     "Open with 'IIT Roorkee spends ₹X crore on electricity annually. "
     "Most of it is wasted or unmonitored.' Show the raw Excel file."),
    ("0:45–2:00", "Dashboard walkthrough",
     "Screen-record the Streamlit app. Show KPI cards, heatmap with Cost-Intensive Zone overlay, "
     "building energy scores with peer benchmarking badges."),
    ("2:00–3:00", "Digital Twin / NILM",
     "Show the Digital Twin tab — select a hostel, view the NILM load breakdown pie chart. "
     "Show the EUI comparison vs. type peers."),
    ("3:00–4:00", "Anomaly intelligence",
     "Show the Anomaly tab with IIT Roorkee event annotations (Thomso, Winter Break). "
     "Click a Faulty Equipment event to see Root Cause confidence score."),
    ("4:00–4:45", "Financial intelligence",
     "Show the What-If slider — move from 5% to 15% behavioral change. "
     "Click an Action Card to see the Shiftable Load Profile chart."),
    ("4:45–5:00", "Closing",
     "Show the SaaS vision slide. '900+ universities in India, same problem, "
     "same solution. GreenCampus is ready to scale.'"),
]
for time, title, desc in script:
    lines.append(f"- **[{time}] {title}:** {desc}\n")

# ── WRITE FILE ────────────────────────────────────────────────
report_path = "outputs/GreenCampus_Insight_Report.md"
with open(report_path, "w", encoding="utf-8") as f:
    f.writelines(lines)

print(f"✓ Report saved: {report_path}")
print(f"  Total saving : ₹{total_saving:,}")
print(f"  CO₂ saved    : {saved_co2:.1f} tonnes/year")
print(f"  Trees equiv  : {trees:,}")

