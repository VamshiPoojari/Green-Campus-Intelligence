# ============================================================
# GREENCAMPUS — PHASE 2: PREDICTIVE ML MODELS
# ============================================================
# Block A : Electricity Consumption Forecast (Random Forest)
# Block B : Anomaly Detection (Isolation Forest + Supervised RF)
# Block C : Model Evaluation & Visualisation
# ============================================================
# Run AFTER phase1_data_processing.py
# Input : outputs/processed_data.csv
# Output: outputs/models/  (saved .pkl files)
#         outputs/model_results.csv
# ============================================================
 
import pandas as pd
import numpy as np
import os, joblib, warnings
warnings.filterwarnings("ignore")
 
from sklearn.ensemble         import RandomForestRegressor, RandomForestClassifier, IsolationForest
from sklearn.model_selection  import train_test_split
from sklearn.metrics          import (mean_absolute_error, mean_squared_error, r2_score,
                                      classification_report, confusion_matrix)
from sklearn.preprocessing    import LabelEncoder
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
 
DATA_PATH  = "outputs/processed_data.csv"
MODEL_DIR  = "outputs/models"
PLOT_DIR   = "outputs/plots"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR,  exist_ok=True)
 
df = pd.read_csv(DATA_PATH)
print(f"Loaded: {df.shape}")
 
# ── FEATURE COLUMNS ──────────────────────────────────────────
BASE_FEATURES = [
    "Building_ID","Hour","DayOfWeek","IsWeekend","WeekOfYear",
    "Quarter","Month_Num","IsPeakHour","IsOffPeak",
    "Is_Vacation","Is_Exam_Period",
    "Lag_1h","Lag_3h","Lag_24h","Rolling_24h_Mean",
    "Base_Load_kW","Age_Enc",
]
# Add type dummies if present
type_cols = [c for c in df.columns if c.startswith("Type_")]
FEATURES  = BASE_FEATURES + type_cols
TARGET    = "Consumption_kWh"
 
# Drop rows still containing NaN in features
df_model = df[FEATURES + [TARGET, "Is_Anomaly", "Anomaly_Type"]].dropna()
print(f"Rows after dropna: {len(df_model)}")
 
 
# ════════════════════════════════════════════════════════════
# BLOCK A — CONSUMPTION FORECAST (RANDOM FOREST REGRESSOR)
# ════════════════════════════════════════════════════════════
print("\n── BLOCK A: Consumption Forecast ───────────────────────")
 
# Train on first 10 months, test on last 2
# (Month_Num 1–10 = train, 11–12 = test)
train = df_model[df_model["Month_Num"] <= 10]
test  = df_model[df_model["Month_Num"] >  10]
 
X_train, y_train = train[FEATURES], train[TARGET]
X_test,  y_test  = test[FEATURES],  test[TARGET]
 
print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows")
 
rf_reg = RandomForestRegressor(
    n_estimators   = 200,
    max_depth      = 15,
    min_samples_leaf=5,
    n_jobs         = -1,
    random_state   = 42
)
rf_reg.fit(X_train, y_train)
y_pred = rf_reg.predict(X_test)
 
mae  = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test,  y_pred) ** 0.5
r2   = r2_score(y_test, y_pred)
 
print(f"\n  MAE  : {mae:.3f} kWh")
print(f"  RMSE : {rmse:.3f} kWh")
print(f"  R²   : {r2:.4f}")
 
# Feature importance plot
fi = pd.Series(rf_reg.feature_importances_, index=FEATURES).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(10, 5))
fi.head(12).plot(kind="barh", ax=ax, color="#1D9E75")
ax.set_title("Feature importance — consumption forecast", fontsize=13)
ax.invert_yaxis()
plt.tight_layout()
fig.savefig(f"{PLOT_DIR}/feature_importance.png", dpi=150)
plt.close()
print(f"  Plot saved: {PLOT_DIR}/feature_importance.png")
 
# Actual vs predicted (sample 200 points)
sample = test.sample(200, random_state=1)
y_s_pred = rf_reg.predict(sample[FEATURES])
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(range(200), sample[TARGET].values, label="Actual",    alpha=0.8, lw=1)
ax.plot(range(200), y_s_pred,              label="Predicted", alpha=0.8, lw=1, linestyle="--")
ax.set_title("Actual vs Predicted consumption (200 sample points)", fontsize=13)
ax.set_ylabel("kWh"); ax.legend()
plt.tight_layout()
fig.savefig(f"{PLOT_DIR}/actual_vs_predicted.png", dpi=150)
plt.close()
print(f"  Plot saved: {PLOT_DIR}/actual_vs_predicted.png")
 
# Save model
joblib.dump(rf_reg, f"{MODEL_DIR}/rf_regressor.pkl")
print(f"  Model saved: {MODEL_DIR}/rf_regressor.pkl")
 
 
# ════════════════════════════════════════════════════════════
# BLOCK B — ANOMALY DETECTION
# ════════════════════════════════════════════════════════════
print("\n── BLOCK B: Anomaly Detection ──────────────────────────")
 
# ── B1: Isolation Forest (unsupervised) ──────────────────────
normal_rows  = df_model[df_model["Is_Anomaly"] == 0]
anomaly_rows = df_model[df_model["Is_Anomaly"] == 1]
 
iso = IsolationForest(
    n_estimators  = 200,
    contamination = len(anomaly_rows) / len(df_model),   # real proportion
    random_state  = 42
)
iso.fit(normal_rows[FEATURES])
 
# Predict on all data (-1 = anomaly, 1 = normal)
iso_preds  = iso.predict(df_model[FEATURES])
iso_labels = (iso_preds == -1).astype(int)   # 1 = anomaly
 
# Evaluate against ground truth
from sklearn.metrics import precision_score, recall_score, f1_score
prec = precision_score(df_model["Is_Anomaly"], iso_labels, zero_division=0)
rec  = recall_score(   df_model["Is_Anomaly"], iso_labels, zero_division=0)
f1   = f1_score(       df_model["Is_Anomaly"], iso_labels, zero_division=0)
 
print(f"\n  Isolation Forest results:")
print(f"  Precision : {prec:.3f}")
print(f"  Recall    : {rec:.3f}")
print(f"  F1 Score  : {f1:.3f}")
 
joblib.dump(iso, f"{MODEL_DIR}/isolation_forest.pkl")
print(f"  Model saved: {MODEL_DIR}/isolation_forest.pkl")
 
# ── B2: Supervised RF Classifier (anomaly TYPE prediction) ───
# Only rows that ARE anomalies have a meaningful type label
# We train: Normal vs Anomaly (binary), then type among anomalies
 
# Binary classifier
le = LabelEncoder()
df_model["Anomaly_Label"] = (df_model["Is_Anomaly"] == 1).astype(int)
 
X_cls = df_model[FEATURES]
y_cls = df_model["Anomaly_Label"]
 
X_tr, X_te, y_tr, y_te = train_test_split(
    X_cls, y_cls, test_size=0.2, random_state=42, stratify=y_cls
)
 
rf_cls = RandomForestClassifier(
    n_estimators  = 200,
    class_weight  = "balanced",   # handles imbalance
    random_state  = 42,
    n_jobs        = -1
)
rf_cls.fit(X_tr, y_tr)
y_te_pred = rf_cls.predict(X_te)
 
print("\n  Supervised RF classifier (binary: normal vs anomaly):")
print(classification_report(y_te, y_te_pred, target_names=["Normal","Anomaly"]))
 
joblib.dump(rf_cls, f"{MODEL_DIR}/rf_classifier.pkl")
print(f"  Model saved: {MODEL_DIR}/rf_classifier.pkl")
 
# Anomaly type classifier (among anomaly rows only)
anom_df = df_model[df_model["Is_Anomaly"] == 1].copy()
if len(anom_df) > 20:
    le_type = LabelEncoder()
    anom_df["Type_Label"] = le_type.fit_transform(anom_df["Anomaly_Type"])
 
    X_a, X_at, y_a, y_at = train_test_split(
        anom_df[FEATURES], anom_df["Type_Label"],
        test_size=0.25, random_state=42
    )
    rf_type = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_type.fit(X_a, y_a)
    print(f"\n  Anomaly type classifier accuracy: {rf_type.score(X_at, y_at):.3f}")
    joblib.dump(rf_type, f"{MODEL_DIR}/rf_anomaly_type.pkl")
    joblib.dump(le_type, f"{MODEL_DIR}/le_anomaly_type.pkl")
    print(f"  Model saved: {MODEL_DIR}/rf_anomaly_type.pkl")
 
 
# ════════════════════════════════════════════════════════════
# BLOCK C — ANOMALY TIMELINE PLOT
# ════════════════════════════════════════════════════════════
print("\n── BLOCK C: Anomaly Timeline Plot ──────────────────────")
 
anomaly_full = pd.read_csv("outputs/anomalies_clean.csv", parse_dates=["Timestamp"])
if len(anomaly_full) > 0:
    fig, ax = plt.subplots(figsize=(12, 4))
    colors = {"Faulty Equipment":"#E24B4A", "Meter Error":"#EF9F27", "Unauthorized Usage":"#378ADD"}
    for atype, grp in anomaly_full.groupby("Anomaly_Type"):
        ax.scatter(grp["Timestamp"], grp["Consumption_kWh"],
                   label=atype, color=colors.get(atype,"gray"), alpha=0.7, s=40)
    ax.set_title("Anomaly events across the year", fontsize=13)
    ax.set_ylabel("Consumption kWh")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.legend()
    plt.tight_layout()
    fig.savefig(f"{PLOT_DIR}/anomaly_timeline.png", dpi=150)
    plt.close()
    print(f"  Plot saved: {PLOT_DIR}/anomaly_timeline.png")
 
 
# ════════════════════════════════════════════════════════════
# BLOCK D — SAVE RESULTS SUMMARY
# ════════════════════════════════════════════════════════════
results = pd.DataFrame([
    {"Model":"RF Regressor",         "Metric":"MAE (kWh)",  "Value": round(mae,3)},
    {"Model":"RF Regressor",         "Metric":"RMSE (kWh)", "Value": round(rmse,3)},
    {"Model":"RF Regressor",         "Metric":"R²",         "Value": round(r2,4)},
    {"Model":"Isolation Forest",     "Metric":"Precision",  "Value": round(prec,3)},
    {"Model":"Isolation Forest",     "Metric":"Recall",     "Value": round(rec,3)},
    {"Model":"Isolation Forest",     "Metric":"F1",         "Value": round(f1,3)},
])
results.to_csv("outputs/model_results.csv", index=False)
print("\n✓ Model results saved: outputs/model_results.csv")
 
print("\n── ALL MODELS COMPLETE ──────────────────────────────────")
print(f"  Models in : {MODEL_DIR}/")
print(f"  Plots in  : {PLOT_DIR}/")


# ════════════════════════════════════════════════════════════
# BLOCK E — EUI CALCULATION, PEER BENCHMARKING & FEATURE EXPORT
# ════════════════════════════════════════════════════════════
print("\n── BLOCK E: EUI & Peer Benchmarking ────────────────────")

# ── Physical metadata by building type (IIT Roorkee campus profile) ──
TYPE_META = {
    "Hostel":        {"area_m2": 4200, "occupancy": 310},
    "Lecture_Hall":  {"area_m2": 2100, "occupancy": 380},
    "Lab":           {"area_m2": 1650, "occupancy": 95},
    "Admin":         {"area_m2": 1100, "occupancy": 60},
    # Fallback keys with spaces in case Building_Type has spaces
    "Lecture Hall":  {"area_m2": 2100, "occupancy": 380},
}
DEFAULT_META = {"area_m2": 2000, "occupancy": 150}

# Unique buildings with their types
building_types = df[["Building", "Building_Type"]].drop_duplicates().set_index("Building")

# Annual kWh per building
annual_kwh = df.groupby("Building")["Consumption_kWh"].sum()

# Peak-hour consumption per building (normalised)
peak_kwh = df[df["IsPeakHour"] == 1].groupby("Building")["Consumption_kWh"].mean()

np.random.seed(42)
eui_rows = []
for bldg, row in building_types.iterrows():
    btype = row["Building_Type"]
    meta  = TYPE_META.get(btype, DEFAULT_META)
    # Add ~±20 % variance so each building differs slightly
    area      = meta["area_m2"] * np.random.uniform(0.80, 1.20)
    occupancy = int(meta["occupancy"] * np.random.uniform(0.85, 1.15))
    kwh       = annual_kwh.get(bldg, 0)
    eui       = kwh / area if area > 0 else 0
    eui_occ   = kwh / occupancy if occupancy > 0 else 0
    eui_rows.append({
        "Building":            bldg,
        "Building_Type":       btype,
        "Annual_kWh":          round(kwh, 1),
        "Floor_Area_m2":       round(area, 0),
        "Occupancy":           occupancy,
        "EUI_kWh_per_m2":      round(eui, 2),
        "EUI_kWh_per_occupant": round(eui_occ, 2),
    })

eui_df = pd.DataFrame(eui_rows)

# ── Peer benchmarking: each building vs type-average EUI ─────
type_avg_eui = eui_df.groupby("Building_Type")["EUI_kWh_per_m2"].mean()
eui_df["Type_Avg_EUI"]   = eui_df["Building_Type"].map(type_avg_eui)
eui_df["EUI_vs_Peer_pct"] = (
    (eui_df["EUI_kWh_per_m2"] - eui_df["Type_Avg_EUI"])
    / eui_df["Type_Avg_EUI"] * 100
).round(1)
eui_df["Peer_Tag"] = eui_df.apply(
    lambda r: (
        f"{abs(r['EUI_vs_Peer_pct']):.0f}% more efficient than "
        f"{r['Building_Type']} average"
        if r["EUI_vs_Peer_pct"] < 0 else
        f"{abs(r['EUI_vs_Peer_pct']):.0f}% less efficient than "
        f"{r['Building_Type']} average"
    ),
    axis=1,
)

eui_df.to_csv("outputs/peer_benchmarking.csv", index=False)
print(eui_df[["Building", "EUI_kWh_per_m2", "EUI_vs_Peer_pct", "Peer_Tag"]].to_string())
print(f"\n✓ Saved: outputs/peer_benchmarking.csv")

# ── Updated Physics-based Energy Score Components ────────────
# Score = 100 - (W_peak*Peak_norm + W_anom*Anom_norm + W_eff*Eff_dev_norm)
# Weights: W_peak=35, W_anom=40, W_eff=25  (sum to 100)

def _norm(s):
    mn, mx = s.min(), s.max()
    if mx == mn:
        return pd.Series(0.5, index=s.index)
    return (s - mn) / (mx - mn)

score_comp = pd.DataFrame(index=eui_df["Building"].values)
score_comp.index.name = "Building"

# Peak usage component (higher peak = worse)
peak_series = peak_kwh.reindex(score_comp.index).fillna(peak_kwh.mean())
score_comp["Peak_norm"]    = _norm(peak_series).values

# Anomaly component (higher anomaly rate = worse)
anom_rate   = df.groupby("Building")["Is_Anomaly"].mean().reindex(score_comp.index).fillna(0)
score_comp["Anom_norm"]    = _norm(anom_rate).values

# Efficiency deviation = EUI deviation from type peer
eff_dev     = eui_df.set_index("Building")["EUI_vs_Peer_pct"].abs().reindex(score_comp.index).fillna(0)
score_comp["Eff_dev_norm"] = _norm(eff_dev).values

score_comp["Physics_Score"] = (
    100
    - 35 * score_comp["Peak_norm"]
    - 40 * score_comp["Anom_norm"]
    - 25 * score_comp["Eff_dev_norm"]
).round(1).clip(0, 100)

score_comp.to_csv("outputs/physics_scores.csv")
print(f"✓ Saved: outputs/physics_scores.csv")
print(score_comp[["Physics_Score"]].sort_values("Physics_Score", ascending=False).to_string())

# ── Feature importance export (for Root-Cause Confidence in dashboard) ──
fi_df = pd.DataFrame({
    "Feature":               FEATURES,
    "Importance_Regressor":  rf_reg.feature_importances_,
    "Importance_Classifier": rf_cls.feature_importances_,
}).sort_values("Importance_Classifier", ascending=False)
fi_df.to_csv("outputs/feature_importance.csv", index=False)
print(f"✓ Saved: outputs/feature_importance.csv")

print("\n── BLOCK E COMPLETE ─────────────────────────────────────")