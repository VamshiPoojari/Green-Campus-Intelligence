import pandas as pd
import numpy as np
import os
 
EXCEL_PATH = "GreenCampus_Dataset.xlsx"
OUT_DIR    = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)
 
# ── 1. LOAD ALL SHEETS ───────────────────────────────────────
print("Loading sheets...")
hourly   = pd.read_excel(EXCEL_PATH, sheet_name="Hourly_Raw_Data")
anomalies= pd.read_excel(EXCEL_PATH, sheet_name="Anomalies_Log")
bldg_ref = pd.read_excel(EXCEL_PATH, sheet_name="Building_Reference")
print(f"  Hourly rows : {len(hourly)}")
print(f"  Anomaly rows: {len(anomalies)}")
 
# ── 2. PARSE DATETIME ────────────────────────────────────────
hourly["Timestamp"] = pd.to_datetime(hourly["Timestamp"])
hourly["Date"]      = pd.to_datetime(hourly["Date"])
 
# ── 3. BASIC CLEANING ────────────────────────────────────────
print("\nMissing values before cleaning:")
print(hourly.isnull().sum()[hourly.isnull().sum() > 0])
 
# Fill any missing consumption with building-hour median
hourly["Consumption_kWh"] = hourly.groupby(["Building","Hour"])[
    "Consumption_kWh"].transform(lambda x: x.fillna(x.median()))
 
# Drop duplicates
before = len(hourly)
hourly.drop_duplicates(subset=["Timestamp","Building"], inplace=True)
print(f"\nDuplicates removed: {before - len(hourly)}")
 
# ── 4. FEATURE ENGINEERING ───────────────────────────────────
print("\nEngineering features...")
 
# Time features
hourly["DayOfWeek"]  = hourly["Timestamp"].dt.dayofweek        # 0=Mon
hourly["IsWeekend"]  = (hourly["DayOfWeek"] >= 5).astype(int)
hourly["WeekOfYear"] = hourly["Timestamp"].dt.isocalendar().week.astype(int)
hourly["Quarter"]    = hourly["Timestamp"].dt.quarter
 
# Peak hour flag: 8–10am and 6–9pm on weekdays
def is_peak(row):
    if row["IsWeekend"]:
        return 0
    h = row["Hour"]
    return 1 if (8 <= h <= 10) or (18 <= h <= 21) else 0
 
hourly["IsPeakHour"] = hourly.apply(is_peak, axis=1)
 
# Night/off-peak: 11pm–5am
hourly["IsOffPeak"] = ((hourly["Hour"] >= 23) | (hourly["Hour"] <= 5)).astype(int)
 
# Boolean → int
hourly["Is_Vacation"]    = hourly["Is_Vacation"].astype(int)
hourly["Is_Exam_Period"] = hourly["Is_Exam_Period"].astype(int)
hourly["Is_Anomaly"]     = hourly["Is_Anomaly"].astype(int)
 
# ── 5. LAG FEATURES (per building) ───────────────────────────
hourly.sort_values(["Building","Timestamp"], inplace=True)
 
for lag in [1, 3, 24]:
    col = f"Lag_{lag}h"
    hourly[col] = hourly.groupby("Building")["Consumption_kWh"].shift(lag)
 
# Rolling mean: 24-hour window per building
hourly["Rolling_24h_Mean"] = (
    hourly.groupby("Building")["Consumption_kWh"]
    .transform(lambda x: x.rolling(24, min_periods=1).mean())
)
 
# Deviation from rolling mean (detects anomalies later)
hourly["Deviation_From_Mean"] = (
    hourly["Consumption_kWh"] - hourly["Rolling_24h_Mean"]
)
 
# ── 6. MERGE BUILDING REFERENCE ──────────────────────────────
bldg_ref = bldg_ref.rename(columns={
    "Building": "Building",
    "Type": "Bldg_Type_Ref",
    "Base Load (kW)": "Base_Load_kW",
    "Age Category": "Age_Category"
})
hourly = hourly.merge(
    bldg_ref[["Building","Base_Load_kW","Age_Category"]],
    on="Building", how="left"
)
 
# Age category encoding
age_map = {"New": 0, "Mid": 1, "Old": 2}
hourly["Age_Enc"] = hourly["Age_Category"].map(age_map).fillna(1)
 
# ── 7. ONE-HOT ENCODE BUILDING TYPE ──────────────────────────
type_dummies = pd.get_dummies(hourly["Building_Type"], prefix="Type")
hourly = pd.concat([hourly, type_dummies], axis=1)
 
# ── 8. BUILDING LABEL ENCODING ───────────────────────────────
hourly["Building_ID"] = hourly["Building"].astype("category").cat.codes
 
# ── 9. CO2 COLUMN (verify / recompute) ───────────────────────
CO2_FACTOR = 0.82   # kg per kWh (India grid 2025)
TARIFF     = 7.5    # ₹ per kWh
 
hourly["CO2_kg_calc"] = hourly["Consumption_kWh"] * CO2_FACTOR
hourly["Cost_INR_calc"]= hourly["Consumption_kWh"] * TARIFF
 
# ── 10. FINAL FEATURE SET FOR ML ─────────────────────────────
ML_FEATURES = [
    "Building", "Building_Type", # Added to fix downstream scripts
    "Building_ID","Hour","DayOfWeek","IsWeekend","WeekOfYear",
    "Quarter","Month_Num","IsPeakHour","IsOffPeak",
    "Is_Vacation","Is_Exam_Period",
    "Lag_1h","Lag_3h","Lag_24h","Rolling_24h_Mean","Deviation_From_Mean",
    "Base_Load_kW","Age_Enc",
    "Type_boys_hostel","Type_girls_hostel","Type_lecture_hall","Type_coed_hostel",
    "Consumption_kWh",   # target
    "Is_Anomaly",        # for anomaly model
    "Anomaly_Type",      # for supervised classification
]
 
# Keep only columns that exist (type dummies depend on data)
existing_cols = [c for c in ML_FEATURES if c in hourly.columns]
ml_df = hourly[existing_cols].copy()
 
# Drop rows with NaN lags (first 24 rows per building)
ml_df.dropna(subset=["Lag_1h","Lag_3h","Lag_24h"], inplace=True)
 
print(f"\nFinal ML dataset shape: {ml_df.shape}")
print(ml_df.dtypes)
 
# ── 11. SAVE OUTPUTS ─────────────────────────────────────────
ml_df.to_csv(f"{OUT_DIR}/processed_data.csv", index=False)
print(f"\n✓ Saved: {OUT_DIR}/processed_data.csv")
 
# Clean anomalies log
anomalies["Timestamp"] = pd.to_datetime(anomalies["Timestamp"])
anomalies.to_csv(f"{OUT_DIR}/anomalies_clean.csv", index=False)
print(f"✓ Saved: {OUT_DIR}/anomalies_clean.csv")
 
# Summary stats
print("\n── SUMMARY ──────────────────────────────────────────────")
print(f"Buildings      : {hourly['Building'].nunique()}")
print(f"Date range     : {hourly['Date'].min().date()} → {hourly['Date'].max().date()}")
print(f"Anomaly rows   : {hourly['Is_Anomaly'].sum()} ({hourly['Is_Anomaly'].mean()*100:.1f}%)")
print(f"Total kWh      : {hourly['Consumption_kWh'].sum():,.0f}")
print(f"Total cost (₹) : {hourly['Cost_INR_calc'].sum():,.0f}")
print(f"Total CO₂ (kg) : {hourly['CO2_kg_calc'].sum():,.0f}")
print("─────────────────────────────────────────────────────────")
 