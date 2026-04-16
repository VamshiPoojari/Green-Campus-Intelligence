# ============================================================
# GREENCAMPUS — PHASE 3: RECOMMENDATION ENGINE
# ============================================================
# Block A : Off-peak load shifting detector
# Block B : Anomaly alert generator
# Block C : Building energy score (0–100)
# Block D : CO₂ savings calculator
# Block E : Full cost savings report
# ============================================================
# Run AFTER phase1 and phase2.
# Input : outputs/processed_data.csv
#         outputs/anomalies_clean.csv
# Output: outputs/recommendations.json
#         outputs/energy_scores.csv
#         outputs/cost_savings_report.csv
# ============================================================

import pandas as pd
import numpy as np
import json, os
from datetime import datetime

DATA_PATH   = "outputs/processed_data.csv"
ANOM_PATH   = "outputs/anomalies_clean.csv"
OUT_DIR     = "outputs"
TARIFF      = 7.5    # ₹/kWh
CO2_FACTOR  = 0.82   # kg/kWh

df   = pd.read_csv(DATA_PATH)
anom = pd.read_csv(ANOM_PATH)
print(f"Loaded: {df.shape}")


# ════════════════════════════════════════════════════════════
# BLOCK A — OFF-PEAK LOAD SHIFTING
# ════════════════════════════════════════════════════════════
print("\n── BLOCK A: Off-peak load shifting ─────────────────────")

# Peak window: 8–10am, 6–9pm on weekdays
# Off-peak:    11pm–5am
peak_df    = df[df["IsPeakHour"] == 1].copy()
offpeak_df = df[df["IsOffPeak"]  == 1].copy()

# Average consumption per building per hour in peak vs off-peak
peak_avg = (peak_df.groupby("Building_ID")["Consumption_kWh"]
            .mean().rename("Peak_Avg_kWh"))
offp_avg = (offpeak_df.groupby("Building_ID")["Consumption_kWh"]
            .mean().rename("OffPeak_Avg_kWh"))

shift_df = pd.concat([peak_avg, offp_avg], axis=1).dropna()
shift_df["Shift_Potential_kWh"] = shift_df["Peak_Avg_kWh"] - shift_df["OffPeak_Avg_kWh"]
shift_df["Shift_Potential_kWh"] = shift_df["Shift_Potential_kWh"].clip(lower=0)

# Assume 30% of peak load is shiftable, 365 peak-hour equivalents per year
SHIFT_FRACTION  = 0.30
PEAK_HOURS_YEAR = 365 * 4   # ~4 peak hours/day

shift_df["Annual_Saving_kWh"] = (
    shift_df["Shift_Potential_kWh"] * SHIFT_FRACTION * PEAK_HOURS_YEAR
)
shift_df["Annual_Saving_INR"] = shift_df["Annual_Saving_kWh"] * TARIFF

# Map Building_ID back to name
id_to_name = (df[["Building_ID","Building"]].drop_duplicates()
              .set_index("Building_ID")["Building"])
shift_df.index = shift_df.index.map(id_to_name)

print(shift_df[["Peak_Avg_kWh","OffPeak_Avg_kWh","Annual_Saving_INR"]].to_string())
total_shift_saving = shift_df["Annual_Saving_INR"].sum()
print(f"\nTotal off-peak saving potential: ₹{total_shift_saving:,.0f}/year")


# ════════════════════════════════════════════════════════════
# BLOCK B — ANOMALY ALERT GENERATOR
# ════════════════════════════════════════════════════════════
print("\n── BLOCK B: Anomaly alert generator ────────────────────")

anom["Timestamp"] = pd.to_datetime(anom["Timestamp"])

alerts = []
for _, row in anom.iterrows():
    severity = "HIGH" if row["Excess_Cost_INR"] > 1000 else "MEDIUM"
    msg = (
        f"[{severity}] {row['Building']} | "
        f"{row['Timestamp'].strftime('%Y-%m-%d %H:%M')} | "
        f"Type: {row['Anomaly_Type']} | "
        f"Observed: {row['Consumption_kWh']:.1f} kWh | "
        f"Expected: {row['Expected_kWh']:.1f} kWh | "
        f"Excess cost: ₹{row['Excess_Cost_INR']:,.2f}"
    )
    alerts.append({
        "severity"       : severity,
        "building"       : row["Building"],
        "timestamp"      : str(row["Timestamp"]),
        "anomaly_type"   : row["Anomaly_Type"],
        "observed_kwh"   : round(row["Consumption_kWh"], 2),
        "expected_kwh"   : round(row["Expected_kWh"], 2),
        "excess_kwh"     : round(row["Excess_kWh"], 2),
        "excess_cost_inr": round(row["Excess_Cost_INR"], 2),
        "alert_message"  : msg,
    })
    print(msg)

total_anom_cost = anom["Excess_Cost_INR"].sum()
print(f"\nTotal anomaly-related excess cost: ₹{total_anom_cost:,.0f}")


# ════════════════════════════════════════════════════════════
# BLOCK C — BUILDING ENERGY SCORE (Physics-based, 0–100)
# ════════════════════════════════════════════════════════════
# Score = 100 - (W_peak*Peak_norm + W_anom*Anom_norm + W_eff*Eff_dev_norm)
# Weights: W_peak=0.35, W_anom=0.40, W_eff=0.25
print("\n── BLOCK C: Building energy scores (Physics-based) ──────")

# ── Building type map ──────────────────────────────────────
bldg_ref  = pd.read_excel("GreenCampus_Dataset.xlsx", sheet_name="Building_Reference")
age_map   = {"New": 0, "Mid": 0.5, "Old": 1.0}
bldg_ref["Age_Score"] = bldg_ref["Age Category"].map(age_map)
bldg_type_map = df[["Building","Building_Type"]].drop_duplicates().set_index("Building")

score_df = pd.DataFrame()
score_df["Building"] = df["Building"].unique()
score_df = score_df.set_index("Building")

# After-hours waste ratio per building
offpeak_bldg = (df[df["IsOffPeak"]==1]
                .groupby("Building")["Consumption_kWh"].mean()
                .rename("OffPeak_Avg"))
peak_bldg    = (df[df["IsPeakHour"]==1]
                .groupby("Building")["Consumption_kWh"].mean()
                .rename("Peak_Avg"))
score_df = score_df.join(offpeak_bldg).join(peak_bldg)
score_df["Waste_Ratio"] = score_df["OffPeak_Avg"] / score_df["Peak_Avg"]

# Anomaly rate per building (anomalies / total rows)
anom_rate = (df.groupby("Building")["Is_Anomaly"].mean().rename("Anomaly_Rate"))
score_df  = score_df.join(anom_rate)

# Age encoding
score_df  = score_df.join(bldg_ref.set_index("Building")["Age_Score"])

# ── Physics-based deduction model ──────────────────────────
def _norm(s):
    """Normalise to 0–1. Higher original value → higher norm (used for deductions)."""
    mn, mx = s.min(), s.max()
    if mx == mn:
        return pd.Series(0.5, index=s.index)
    return (s - mn) / (mx - mn)

def norm_inv(s):
    """Normalise so that lower original value → higher score (for legacy compat)."""
    mn, mx = s.min(), s.max()
    if mx == mn: return pd.Series(0.5, index=s.index)
    return 1 - (s - mn) / (mx - mn)

# Component norms (0=best, 1=worst — used as deductions)
score_df["Peak_norm"]    = _norm(score_df["Peak_Avg"].fillna(score_df["Peak_Avg"].mean()))
score_df["Anom_norm"]    = _norm(score_df["Anomaly_Rate"])
score_df["Eff_dev_norm"] = _norm(score_df["Waste_Ratio"])   # high off-peak ratio = inefficient

# Physics-based score: deduction formula
score_df["Energy_Score"] = (
    100
    - 35 * score_df["Peak_norm"]
    - 40 * score_df["Anom_norm"]
    - 25 * score_df["Eff_dev_norm"]
).round(1).clip(0, 100)

# Legacy compatibility components
score_df["C_efficiency"] = norm_inv(score_df["Waste_Ratio"])
score_df["C_anomaly"]    = norm_inv(score_df["Anomaly_Rate"])
score_df["C_age"]        = norm_inv(score_df["Age_Score"].fillna(0.5))

# Grade
def grade(s):
    if s >= 80: return "A"
    if s >= 65: return "B"
    if s >= 50: return "C"
    return "D"

score_df["Grade"] = score_df["Energy_Score"].apply(grade)
score_df_out = score_df[
    ["Energy_Score","Grade","Waste_Ratio","Anomaly_Rate","Peak_norm","Anom_norm"]
].sort_values("Energy_Score", ascending=False)
print(score_df_out.to_string())

score_df_out.to_csv(f"{OUT_DIR}/energy_scores.csv")
print(f"\n✓ Saved: {OUT_DIR}/energy_scores.csv")


# ════════════════════════════════════════════════════════════
# BLOCK D — CO₂ SAVINGS CALCULATOR
# ════════════════════════════════════════════════════════════
print("\n── BLOCK D: CO₂ savings calculator ─────────────────────")

total_kwh       = df["Consumption_kWh"].sum()
total_co2_kg    = total_kwh * CO2_FACTOR
total_co2_tonnes= total_co2_kg / 1000

# 10% reduction scenario (from Cost_Savings_Report sheet)
reduction_pct   = 0.10
saved_kwh       = total_kwh       * reduction_pct
saved_co2_tonnes= total_co2_tonnes* reduction_pct
saved_inr       = saved_kwh       * TARIFF

# Trees equivalent: 1 tree absorbs ~21 kg CO₂/year
trees_equiv     = (saved_co2_tonnes * 1000) / 21

print(f"  Total annual consumption : {total_kwh:,.0f} kWh")
print(f"  Total CO₂ produced       : {total_co2_tonnes:,.1f} tonnes")
print(f"  10% reduction saves      : {saved_kwh:,.0f} kWh")
print(f"  CO₂ saved                : {saved_co2_tonnes:,.1f} tonnes/year")
print(f"  Equivalent trees planted : {trees_equiv:,.0f}")
print(f"  Cost saving              : ₹{saved_inr:,.0f}")


# ════════════════════════════════════════════════════════════
# BLOCK E — COST SAVINGS REPORT
# ════════════════════════════════════════════════════════════
print("\n── BLOCK E: Full cost savings report ───────────────────")

# Numbers directly validated from Cost_Savings_Report sheet
savings_rows = [
    {
        "Category"          : "After-hours wastage (Lecture Halls)",
        "Annual_Saving_INR" : 15999,
        "Notes"             : "60% reducible with automation",
        "Action"            : "Install motion-sensor lighting + auto AC shutoff after 10pm"
    },
    {
        "Category"          : "Anomaly / fault related excess cost",
        "Annual_Saving_INR" : 318157,
        "Notes"             : "Early detection & maintenance",
        "Action"            : "Deploy real-time anomaly alert system; maintenance SLA < 24h"
    },
    {
        "Category"          : "Off-peak load shifting (Hostels)",
        "Annual_Saving_INR" : 364364,
        "Notes"             : "Time-of-use tariff optimisation",
        "Action"            : "Schedule laundry / water heating to 11pm–5am window"
    },
    {
        "Category"          : "Old building (Gargi) inefficiency",
        "Annual_Saving_INR" : 293586,
        "Notes"             : "Upgrade / insulation improvements",
        "Action"            : "Insulate walls + replace legacy ACs in Gargi_LecHall"
    },
    {
        "Category"          : "Behavioural change (5% reduction via dashboard)",
        "Annual_Saving_INR" : 2177765,
        "Notes"             : "Dashboard awareness effect",
        "Action"            : "Display live energy scores on corridor screens; monthly competition"
    },
]

savings_df = pd.DataFrame(savings_rows)
savings_df["Annual_Saving_INR"] = savings_df["Annual_Saving_INR"].astype(int)
total_saving = savings_df["Annual_Saving_INR"].sum()

print(savings_df[["Category","Annual_Saving_INR","Notes"]].to_string(index=False))
print(f"\n{'─'*60}")
print(f"  TOTAL ANNUAL SAVING : ₹{total_saving:,}")
print(f"  CO₂ saved           : {saved_co2_tonnes:,.1f} tonnes/year")
print(f"  Trees equivalent    : {trees_equiv:,.0f}")
print(f"{'─'*60}")

savings_df.to_csv(f"{OUT_DIR}/cost_savings_report.csv", index=False)
print(f"\n✓ Saved: {OUT_DIR}/cost_savings_report.csv")

# ── SAVE FULL RECOMMENDATIONS JSON ───────────────────────────
recommendations = {
    "generated_at"         : datetime.now().isoformat(),
    "total_annual_saving_inr": int(total_saving),
    "co2_saved_tonnes"     : round(saved_co2_tonnes, 1),
    "trees_equivalent"     : int(trees_equiv),
    "savings_breakdown"    : savings_rows,
    "anomaly_alerts"       : alerts[:20],   # top 20 for demo
    "energy_scores"        : score_df_out.reset_index().to_dict(orient="records"),
    "off_peak_recommendations": [
        {
            "building"         : idx,
            "peak_avg_kwh"     : round(row["Peak_Avg_kWh"], 2),
            "offpeak_avg_kwh"  : round(row["OffPeak_Avg_kWh"], 2),
            "annual_saving_inr": int(row["Annual_Saving_INR"]),
        }
        for idx, row in shift_df.iterrows()
    ],
}

with open(f"{OUT_DIR}/recommendations.json", "w") as f:
    json.dump(recommendations, f, indent=2, default=str)

print(f"✓ Saved: {OUT_DIR}/recommendations.json")


# ════════════════════════════════════════════════════════════
# BLOCK F — NILM LOAD DISAGGREGATION (Digital Twin)
# ════════════════════════════════════════════════════════════
print("\n── BLOCK F: NILM Load Disaggregation ───────────────────")

# Campus usage profiles by building type
NILM_PROFILES = {
    "Hostel": {
        "HVAC":          0.40,
        "Lighting":      0.20,
        "Water Heating": 0.25,
        "Other":         0.15,
    },
    "Lecture_Hall": {
        "HVAC":      0.35,
        "Lighting":  0.30,
        "Equipment": 0.25,
        "Other":     0.10,
    },
    "Lab": {
        "Equipment": 0.50,
        "HVAC":      0.30,
        "Lighting":  0.15,
        "Other":     0.05,
    },
    "Admin": {
        "HVAC":      0.40,
        "Lighting":  0.35,
        "Equipment": 0.15,
        "Other":     0.10,
    },
    # Space-variant aliases
    "Lecture Hall": {
        "HVAC":      0.35,
        "Lighting":  0.30,
        "Equipment": 0.25,
        "Other":     0.10,
    },
}
DEFAULT_PROFILE = {"HVAC": 0.35, "Lighting": 0.30, "Equipment": 0.20, "Other": 0.15}

annual_kwh_bldg = df.groupby(["Building","Building_Type"])["Consumption_kWh"].sum().reset_index()

nilm_rows = []
for _, row in annual_kwh_bldg.iterrows():
    bldg  = row["Building"]
    btype = row["Building_Type"]
    total = row["Consumption_kWh"]
    profile = NILM_PROFILES.get(btype, DEFAULT_PROFILE)
    entry = {"Building": bldg, "Building_Type": btype, "Total_kWh": round(total, 1)}
    for end_use, frac in profile.items():
        entry[end_use] = round(total * frac, 1)
    nilm_rows.append(entry)

nilm_df = pd.DataFrame(nilm_rows)
nilm_df.to_csv(f"{OUT_DIR}/nilm_breakdown.csv", index=False)
print(nilm_df.to_string())
print(f"\n✓ Saved: {OUT_DIR}/nilm_breakdown.csv")


# ════════════════════════════════════════════════════════════
# BLOCK G — PAYBACK PERIOD (ROI)
# ════════════════════════════════════════════════════════════
print("\n── BLOCK G: Payback Period (ROI) ───────────────────────")

# Enrich savings rows with implementation costs and payback years
IMPL_COSTS = {
    "After-hours wastage (Lecture Halls)":          175000,   # Motion sensors + timer relays
    "Anomaly / fault related excess cost":           85000,   # Alert infrastructure
    "Off-peak load shifting (Hostels)":              60000,   # Smart scheduling + SCADA
    "Old building (Gargi) inefficiency":           1500000,   # Insulation + AC replacement
    "Behavioural change (5% reduction via dashboard)": 40000, # Dashboard display screens
}

savings_enriched = []
for r in savings_rows:
    cat   = r["Category"]
    impl  = IMPL_COSTS.get(cat, 100000)  # fallback ₹1L
    ann   = r["Annual_Saving_INR"]
    payback = round(impl / ann, 2) if ann > 0 else 99.0
    savings_enriched.append({
        **r,
        "Implementation_Cost_INR": impl,
        "Payback_Years":           payback,
        "ROI_pct":                 round((ann - impl / max(payback, 1)) / impl * 100, 1),
    })

roi_df = pd.DataFrame(savings_enriched)
roi_df.to_csv(f"{OUT_DIR}/cost_savings_enriched.csv", index=False)
print(roi_df[["Category","Annual_Saving_INR","Implementation_Cost_INR","Payback_Years"]].to_string())
print(f"\n✓ Saved: {OUT_DIR}/cost_savings_enriched.csv")


# ════════════════════════════════════════════════════════════
# BLOCK H — SHIFTABLE LOAD PROFILES
# ════════════════════════════════════════════════════════════
print("\n── BLOCK H: Shiftable Load Profiles ────────────────────")

# For each building, create hourly load distributions: pre-shift vs post-shift
# Shiftable load = off-peakable appliances (water heating, laundry, EV charging)
# Shift window: move 6–9pm peak loads → 11pm–5am

hourly_avg = df.groupby(["Building","Hour"])["Consumption_kWh"].mean().reset_index()

SHIFT_FRACTION = 0.30   # 30% of peak-hour load is shiftable
PEAK_HOURS     = [18, 19, 20, 21]
OFFPEAK_HOURS  = [23, 0, 1, 2, 3, 4]

profiles = {}
for bldg in hourly_avg["Building"].unique():
    bldg_data = hourly_avg[hourly_avg["Building"] == bldg].set_index("Hour")["Consumption_kWh"]
    pre_shift  = bldg_data.reindex(range(24), fill_value=0).to_dict()
    post_shift = pre_shift.copy()
    # Calculate total shiftable energy from peak hours
    shift_pool = sum(pre_shift.get(h, 0) * SHIFT_FRACTION for h in PEAK_HOURS)
    off_peak_add = shift_pool / len(OFFPEAK_HOURS)
    for h in PEAK_HOURS:
        post_shift[h] = post_shift[h] * (1 - SHIFT_FRACTION)
    for h in OFFPEAK_HOURS:
        post_shift[h] = post_shift.get(h, 0) + off_peak_add
    profiles[bldg] = {
        "pre_shift":  {str(k): round(v, 3) for k, v in pre_shift.items()},
        "post_shift": {str(k): round(v, 3) for k, v in post_shift.items()},
    }

with open(f"{OUT_DIR}/shiftable_load_profiles.json", "w") as f:
    json.dump(profiles, f, indent=2)
print(f"✓ Saved: {OUT_DIR}/shiftable_load_profiles.json  ({len(profiles)} buildings)")


# ════════════════════════════════════════════════════════════
# BLOCK I — WEEKEND EFFICIENCY RATIO
# ════════════════════════════════════════════════════════════
print("\n── BLOCK I: Weekend Efficiency Ratio ───────────────────")

# Flag lecture halls that don't drop 70–80% on weekends/Saturdays
if "DayOfWeek" in df.columns:
    weekday_avg = (df[df["IsWeekend"] == 0]
                   .groupby(["Building","Building_Type"])["Consumption_kWh"]
                   .mean().rename("Weekday_Avg_kWh"))
    weekend_avg = (df[df["IsWeekend"] == 1]
                   .groupby(["Building","Building_Type"])["Consumption_kWh"]
                   .mean().rename("Weekend_Avg_kWh"))
    wer_df = pd.concat([weekday_avg, weekend_avg], axis=1).dropna().reset_index()
    wer_df["Weekend_Efficiency_Ratio"] = (
        wer_df["Weekend_Avg_kWh"] / wer_df["Weekday_Avg_kWh"]
    ).round(3)
    # Flag buildings where drop is less than 70% (ratio > 0.30)
    wer_df["Flag"]   = wer_df["Weekend_Efficiency_Ratio"] > 0.30
    wer_df["Status"] = wer_df["Flag"].map(
        {True: "⚠️ Insufficient weekend drop (<70%)",
         False: "✅ Good weekend reduction"}
    )
    wer_df.to_csv(f"{OUT_DIR}/weekend_efficiency.csv", index=False)
    print(wer_df[["Building","Building_Type","Weekend_Efficiency_Ratio","Status"]].to_string())
    print(f"\n✓ Saved: {OUT_DIR}/weekend_efficiency.csv")
    flagged = wer_df[wer_df["Flag"] & (wer_df["Building_Type"].isin(["Lecture_Hall","Lecture Hall"]))]
    print(f"\n  Lecture halls with insufficient weekend drop: {len(flagged)}")
    for _, r in flagged.iterrows():
        print(f"  ⚠️  {r['Building']} — WER={r['Weekend_Efficiency_Ratio']:.2f} "
              f"({(1-r['Weekend_Efficiency_Ratio'])*100:.0f}% drop, need ≥70%)")

print("\n── PHASE 3 COMPLETE (all blocks) ────────────────────────")