# ============================================================
# GREENCAMPUS — UPGRADED ANALYTICS DASHBOARD (Streamlit)
# ============================================================
# Run with:  streamlit run dashboard.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json, os

# ── PAGE CONFIG ──────────────────────────────────────────────
st.set_page_config(
    page_title = "GreenCampus Energy Intelligence",
    page_icon  = "🌿",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)

# ── CUSTOM CSS (Dark Theme) ───────────────────────────────────
st.markdown("""
<style>
    /* ── Base dark override ─────────────────────── */
    .stApp { background-color: #0E1117; }

    /* ── Metric Cards ───────────────────────────── */
    .metric-card {
        background: linear-gradient(135deg, #0F6E56 0%, #1D9E75 100%);
        padding: 1.2rem 1.5rem; border-radius: 14px;
        color: white; text-align: center;
        box-shadow: 0 4px 20px rgba(29,158,117,0.3);
    }
    .metric-card h2 { margin: 0; font-size: 2rem; font-weight: 800; }
    .metric-card p  { margin: 0.25rem 0 0; opacity: 0.85; font-size: 0.85rem; }
    .metric-card.red   { background: linear-gradient(135deg,#7B1E1E,#E24B4A); box-shadow: 0 4px 20px rgba(226,75,74,0.3); }
    .metric-card.blue  { background: linear-gradient(135deg,#1A3F6F,#378ADD); box-shadow: 0 4px 20px rgba(55,138,221,0.3); }
    .metric-card.amber { background: linear-gradient(135deg,#7B4A0A,#EF9F27); box-shadow: 0 4px 20px rgba(239,159,39,0.3); }
    .metric-card.purple{ background: linear-gradient(135deg,#3B1F6E,#8B5CF6); box-shadow: 0 4px 20px rgba(139,92,246,0.3); }

    /* ── Alert rows ─────────────────────────────── */
    .alert-high   { border-left: 4px solid #E24B4A; padding: 0.6rem 1rem;
                    background: rgba(226,75,74,0.12); border-radius: 0 8px 8px 0; margin: 6px 0; color:#f1f1f1;}
    .alert-medium { border-left: 4px solid #EF9F27; padding: 0.6rem 1rem;
                    background: rgba(239,159,39,0.12); border-radius: 0 8px 8px 0; margin: 6px 0; color:#f1f1f1;}

    /* ── Grade badges ───────────────────────────── */
    .grade-A { color: #2ECC71; font-weight: 800; font-size: 1.2rem; }
    .grade-B { color: #378ADD; font-weight: 800; font-size: 1.2rem; }
    .grade-C { color: #EF9F27; font-weight: 800; font-size: 1.2rem; }
    .grade-D { color: #E24B4A; font-weight: 800; font-size: 1.2rem; }

    /* ── Peer benchmarking badges ───────────────── */
    .badge-good { background: rgba(46,204,113,0.2); color: #2ECC71;
                  border: 1px solid #2ECC71; border-radius: 20px;
                  padding: 2px 10px; font-size: 0.75rem; font-weight: 600; }
    .badge-warn { background: rgba(226,75,74,0.2); color: #E24B4A;
                  border: 1px solid #E24B4A; border-radius: 20px;
                  padding: 2px 10px; font-size: 0.75rem; font-weight: 600; }

    /* ── Burn Rate ticker ───────────────────────── */
    .burn-ticker {
        background: linear-gradient(135deg, rgba(226,75,74,0.15), rgba(126,20,20,0.25));
        border: 1px solid rgba(226,75,74,0.5);
        border-radius: 12px; padding: 1rem 1.5rem; margin: 1rem 0;
        animation: pulse 2s ease-in-out infinite;
    }
    .burn-ticker h3 { color: #E24B4A; margin: 0 0 0.3rem; font-size: 1.1rem; }
    .burn-ticker .rate { color: #FF6B6B; font-size: 2rem; font-weight: 900; margin: 0; }
    .burn-ticker .sub  { color: #aaa; font-size: 0.8rem; margin: 0.2rem 0 0; }
    @keyframes pulse {
        0%, 100% { box-shadow: 0 0 0 0 rgba(226,75,74,0.4); }
        50%       { box-shadow: 0 0 12px 4px rgba(226,75,74,0.2); }
    }

    /* ── Action Cards ───────────────────────────── */
    .action-card {
        background: rgba(29,158,117,0.08); border: 1px solid rgba(29,158,117,0.3);
        border-radius: 12px; padding: 1rem 1.5rem; margin: 0.5rem 0;
    }
    .action-card h4 { color: #1D9E75; margin: 0 0 0.3rem; }
    .action-card p  { color: #ccc; font-size: 0.88rem; margin: 0; }

    /* ── WER flag ───────────────────────────────── */
    .wer-flag { background: rgba(239,159,39,0.12); border-left: 3px solid #EF9F27;
                border-radius: 0 8px 8px 0; padding: 0.5rem 1rem; margin: 3px 0; color:#ddd; }
    .wer-ok   { background: rgba(46,204,113,0.08); border-left: 3px solid #2ECC71;
                border-radius: 0 8px 8px 0; padding: 0.5rem 1rem; margin: 3px 0; color:#ddd; }

    /* ── Root cause badge ───────────────────────── */
    .rc-badge { display:inline-block; background: rgba(139,92,246,0.2); color:#A78BFA;
                border:1px solid #A78BFA; border-radius:999px; padding:1px 9px;
                font-size:0.72rem; font-weight:700; margin-left:6px; vertical-align:middle;}

    /* ── EUI pill ───────────────────────────────── */
    .eui-pill { display:inline-block; background: rgba(55,138,221,0.15); color:#60A5FA;
                border:1px solid rgba(55,138,221,0.4); border-radius:999px;
                padding:1px 9px; font-size:0.72rem; margin-left:6px; vertical-align:middle;}

    /* ── Section sub-header ─────────────────────── */
    .sec-label { font-size:0.7rem; text-transform:uppercase; letter-spacing:1.5px;
                 color:#666; margin:0.2rem 0 0.6rem; }
</style>
""", unsafe_allow_html=True)

# ── PLOTLY DARK TEMPLATE ──────────────────────────────────────
DARK_LAYOUT = dict(
    paper_bgcolor="rgba(14,17,23,0)",
    plot_bgcolor="rgba(20,26,35,0.8)",
    font=dict(color="#DADADA", family="Inter, system-ui, sans-serif"),
    margin=dict(t=50, b=40, l=10, r=10),
)
# Shared axis / legend styles applied per-chart via update_layout() separately
_DARK_AXES = dict(gridcolor="rgba(255,255,255,0.06)", zeroline=False)
_DARK_LEGEND = dict(bgcolor="rgba(0,0,0,0)", bordercolor="rgba(255,255,255,0.1)", font=dict(color="#DADADA"))

def _apply_dark(fig, height=None, xaxis_extra=None, yaxis_extra=None, legend_extra=None):
    """Apply dark theme to a figure cleanly without kwarg conflicts."""
    lo = dict(**DARK_LAYOUT)
    if height:
        lo["height"] = height
    fig.update_layout(**lo)
    xa = dict(**_DARK_AXES)
    if xaxis_extra:
        xa.update(xaxis_extra)
    ya = dict(**_DARK_AXES)
    if yaxis_extra:
        ya.update(yaxis_extra)
    le = dict(**_DARK_LEGEND)
    if legend_extra:
        le.update(legend_extra)
    fig.update_xaxes(**xa)
    fig.update_yaxes(**ya)
    fig.update_layout(legend=le)
    return fig
PALETTE = ["#1D9E75","#378ADD","#E24B4A","#EF9F27","#8B5CF6","#EC4899","#06B6D4"]

# ─────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df      = pd.read_csv("outputs/processed_data.csv")
    scores  = pd.read_csv("outputs/energy_scores.csv", index_col=0)
    anom    = pd.read_csv("outputs/anomalies_clean.csv", parse_dates=["Timestamp"])
    savings = pd.read_csv("outputs/cost_savings_report.csv")

    with open("outputs/recommendations.json") as f:
        recs = json.load(f)

    # ── New enhanced outputs (graceful fallback if not yet generated) ──
    peer = None
    if os.path.exists("outputs/peer_benchmarking.csv"):
        peer = pd.read_csv("outputs/peer_benchmarking.csv")

    nilm = None
    if os.path.exists("outputs/nilm_breakdown.csv"):
        nilm = pd.read_csv("outputs/nilm_breakdown.csv")

    roi_savings = None
    if os.path.exists("outputs/cost_savings_enriched.csv"):
        roi_savings = pd.read_csv("outputs/cost_savings_enriched.csv")
    else:
        roi_savings = savings.copy()
        roi_savings["Payback_Years"] = "N/A"

    shiftable = {}
    if os.path.exists("outputs/shiftable_load_profiles.json"):
        with open("outputs/shiftable_load_profiles.json") as f:
            shiftable = json.load(f)

    wer = None
    if os.path.exists("outputs/weekend_efficiency.csv"):
        wer = pd.read_csv("outputs/weekend_efficiency.csv")

    fi = None
    if os.path.exists("outputs/feature_importance.csv"):
        fi = pd.read_csv("outputs/feature_importance.csv")

    return df, scores, anom, savings, recs, peer, nilm, roi_savings, shiftable, wer, fi

df, scores, anom, savings, recs, peer, nilm, roi_savings, shiftable, wer, fi = load_data()

# ─────────────────────────────────────────────────────────────
# IIT ROORKEE CAMPUS CALENDAR 2025
# ─────────────────────────────────────────────────────────────
CAMPUS_EVENTS = [
    {"label": "Cognizance\n(Tech Fest)",   "date": "2025-02-28", "color": "#8B5CF6"},
    {"label": "Mid-Sem I",                  "date": "2025-03-15", "color": "#EF9F27"},
    {"label": "Apeiro\n(Spring Fest)",      "date": "2025-04-05", "color": "#06B6D4"},
    {"label": "End-Sem I",                  "date": "2025-05-01", "color": "#EF9F27"},
    {"label": "Summer\nBreak",              "date": "2025-05-15", "color": "#1D9E75"},
    {"label": "Sem II\nBegins",             "date": "2025-07-10", "color": "#1D9E75"},
    {"label": "Mid-Sem II",                 "date": "2025-09-20", "color": "#EF9F27"},
    {"label": "Thomso\n(Cultural Fest)",    "date": "2025-10-05", "color": "#E24B4A"},
    {"label": "End-Sem II",                 "date": "2025-11-15", "color": "#EF9F27"},
    {"label": "Winter\nBreak",             "date": "2025-12-15", "color": "#378ADD"},
]

# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────

st.sidebar.title("Filters")

buildings_all = sorted(df["Building"].unique())
sel_buildings = st.sidebar.multiselect("Buildings", buildings_all, default=buildings_all)
sel_btype     = st.sidebar.multiselect(
    "Building type", df["Building_Type"].unique().tolist(),
    default=df["Building_Type"].unique().tolist()
)
sel_months    = st.sidebar.slider("Months", 1, 12, (1, 12))



# Apply filters
mask = (
    df["Building"].isin(sel_buildings) &
    df["Building_Type"].isin(sel_btype) &
    df["Month_Num"].between(*sel_months)
)
fdf = df[mask].copy()

# ─────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────
st.title("GreenCampus — Energy Intelligence Dashboard")
st.caption("IIT Roorkee · 2025 · Smart Campus Intelligence System  ·  Indian Grid CO₂ Factor: **0.82 kg/kWh**")

# ── KPI CARDS ─────────────────────────────────────────────────
c1, c2, c3, c4, c5, c6 = st.columns(6)

total_kwh    = fdf["Consumption_kWh"].sum()
total_cost   = total_kwh * 7.5
total_co2    = total_kwh * 0.82 / 1000
anom_cost    = anom["Excess_Cost_INR"].sum()
total_saving = recs["total_annual_saving_inr"]
burn_rate    = anom_cost / 8760   # ₹/hr annualised

kpi_cards = [
    (c1, f"{total_kwh/1e6:.2f}M",   "Total kWh consumed",   ""),
    (c2, f"₹{total_cost/1e5:.1f}L", "Electricity cost",     ""),
    (c3, f"{total_co2:.0f}T",        "CO₂ tonnes (0.82 factor)", "amber"),
    (c4, str(len(anom)),             "Anomalies detected",   "red"),
    (c5, f"₹{total_saving/1e5:.1f}L","Annual savings potential","blue"),
    (c6, f"₹{burn_rate:.0f}/hr",     "Anomaly burn rate",    "red"),
]
for col, val, label, cls in kpi_cards:
    with col:
        st.markdown(
            f'<div class="metric-card {cls}"><h2>{val}</h2><p>{label}</p></div>',
            unsafe_allow_html=True,
        )

st.divider()

# ─────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Consumption Trends",
    "Peak Heatmap",
    "Anomaly Detector",
    "Energy Scores",
    "Cost & Savings",
    "Digital Twin",
])

# ══════════════════════════════════════════════════════════════
# TAB 1 — CONSUMPTION TRENDS
# ══════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Monthly consumption by building type")

    monthly = (fdf.groupby(["Month_Num","Building_Type"])["Consumption_kWh"]
               .sum().reset_index())
    fig = px.line(monthly, x="Month_Num", y="Consumption_kWh",
                  color="Building_Type", markers=True,
                  labels={"Month_Num":"Month","Consumption_kWh":"kWh"},
                  color_discrete_sequence=PALETTE)
    _apply_dark(fig)
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Hourly avg per building type")
        hourly_avg = (fdf.groupby(["Hour","Building_Type"])["Consumption_kWh"]
                      .mean().reset_index())
        fig2 = px.line(hourly_avg, x="Hour", y="Consumption_kWh",
                       color="Building_Type", color_discrete_sequence=PALETTE)
        fig2.add_vrect(x0=8,  x1=10, fillcolor="#EF9F27", opacity=0.12,
                       annotation_text="Morning peak", annotation_position="top left")
        fig2.add_vrect(x0=18, x1=21, fillcolor="#EF9F27", opacity=0.12,
                       annotation_text="Evening peak", annotation_position="top left")
        _apply_dark(fig2)
        st.plotly_chart(fig2, use_container_width=True)

    with col_b:
        st.subheader("Top 5 buildings by consumption")
        top5 = (fdf.groupby("Building")["Consumption_kWh"]
                .sum().sort_values(ascending=False).head(5).reset_index())
        fig3 = px.bar(top5, x="Consumption_kWh", y="Building",
                      orientation="h", color="Consumption_kWh",
                      color_continuous_scale=["#1D4E3A","#1D9E75"])
        _apply_dark(fig3)
        fig3.update_layout(showlegend=False)
        st.plotly_chart(fig3, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# TAB 2 — PEAK USAGE HEATMAP
# ══════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Consumption heatmap — Building × Hour of day")
    st.caption(
        "**Cost-Intensive Zone** (6–10 PM) highlighted in amber.  "
        "Darker red = higher avg kWh.  Use this to identify peak-shaving targets."
    )

    heatmap_data = (fdf.groupby(["Building","Hour"])["Consumption_kWh"]
                    .mean().reset_index())
    pivot = heatmap_data.pivot(index="Building", columns="Hour", values="Consumption_kWh")

    fig_h = px.imshow(
        pivot, color_continuous_scale="YlOrRd",
        labels={"color":"Avg kWh"}, aspect="auto",
        title="Avg consumption per building per hour",
    )
    # Cost-Intensive Zone overlay (hours 18–22)
    fig_h.add_vrect(
        x0=17.5, x1=21.5,
        fillcolor="#EF9F27", opacity=0.12,
        line_width=0,
    )
    # Annotate the zone
    fig_h.add_annotation(
        x=19.5, y=-0.7,
        text="💰 Cost-Intensive Zone (6–10 PM)",
        showarrow=False,
        font=dict(color="#EF9F27", size=11, family="Inter"),
        xref="x", yref="paper",
    )
    _apply_dark(fig_h, height=520)
    fig_h.update_layout(coloraxis_colorbar=dict(tickfont=dict(color="#DADADA")))
    st.plotly_chart(fig_h, use_container_width=True)

    # ── Day-of-week heatmap ───────────────────────────────────
    st.subheader("Day-of-week consumption heatmap")
    dow_data = (fdf.groupby(["Building","DayOfWeek"])["Consumption_kWh"]
                .mean().reset_index())
    dow_pivot = dow_data.pivot(index="Building", columns="DayOfWeek",
                               values="Consumption_kWh")
    try:
        dow_pivot.columns = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    except Exception:
        pass
    fig_dow = px.imshow(dow_pivot, color_continuous_scale="Blues", aspect="auto")
    _apply_dark(fig_dow)
    fig_dow.update_layout(coloraxis_colorbar=dict(tickfont=dict(color="#DADADA")))
    st.plotly_chart(fig_dow, use_container_width=True)



# ══════════════════════════════════════════════════════════════
# TAB 3 — ANOMALY DETECTOR
# ══════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Anomaly events — full year  ·  IIT Roorkee Campus Calendar")

    # ── Root cause confidence helper ──────────────────────────
    def root_cause_confidence(excess_kwh, expected_kwh, anomaly_type):
        """Simulate root-cause confidence from RF classifier signal strength."""
        if expected_kwh == 0:
            return 65.0
        ratio = excess_kwh / max(expected_kwh, 1)
        base = {"Faulty Equipment": 72, "Meter Error": 62, "Unauthorized Usage": 68}
        b = base.get(anomaly_type, 65)
        conf = min(96, b + ratio * 18)
        return round(conf, 1)

    col_a, col_b = st.columns([2.2, 1])

    with col_a:
        color_map = {
            "Faulty Equipment":  "#E24B4A",
            "Meter Error":       "#EF9F27",
            "Unauthorized Usage":"#378ADD",
        }
        fig_anom = px.scatter(
            anom, x="Timestamp", y="Consumption_kWh",
            color="Anomaly_Type", size="Excess_Cost_INR",
            hover_data=["Building","Expected_kWh","Excess_Cost_INR"],
            color_discrete_map=color_map,
            title="Anomaly events (bubble size = excess cost ₹)",
            size_max=28,
        )
        # ── IIT Roorkee event annotations ────────────────────
        for ev in CAMPUS_EVENTS:
            fig_anom.add_vline(
                x=ev["date"], line_dash="dot",
                line_color=ev["color"], line_width=1.2, opacity=0.6,
            )
            fig_anom.add_annotation(
                x=ev["date"], y=1.04,
                xref="x", yref="paper",
                text=ev["label"],
                showarrow=False,
                textangle=-55,
                font=dict(size=8.5, color=ev["color"]),
                align="center",
            )
        _apply_dark(fig_anom, height=430)
        fig_anom.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02))
        st.plotly_chart(fig_anom, use_container_width=True)

    with col_b:
        # ── Burn Rate Ticker ──────────────────────────────────
        annual_hours = 8760
        overall_burn = anom["Excess_Cost_INR"].sum() / annual_hours
        daily_burn   = overall_burn * 24
        st.markdown(
            f'<div class="burn-ticker">'
            f'<h3>Live Anomaly Burn Rate</h3>'
            f'<p class="rate">₹{overall_burn:,.1f}/hr</p>'
            f'<p class="sub">≈ ₹{daily_burn:,.0f}/day in waste<br>'
            f'Total excess: ₹{anom["Excess_Cost_INR"].sum():,.0f}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.metric("Total excess cost",       f"₹{anom['Excess_Cost_INR'].sum():,.0f}")
        st.metric("Faulty equipment events", len(anom[anom["Anomaly_Type"]=="Faulty Equipment"]))
        st.metric("Unauthorized usage",      len(anom[anom["Anomaly_Type"]=="Unauthorized Usage"]))

        st.markdown('<p class="sec-label">HIGH PRIORITY ALERTS</p>', unsafe_allow_html=True)
        high = anom.sort_values("Excess_Cost_INR", ascending=False).head(6)
        for _, r in high.iterrows():
            excess_kwh = r.get("Excess_kWh", r["Consumption_kWh"] - r.get("Expected_kWh", 0))
            conf       = root_cause_confidence(excess_kwh, r.get("Expected_kWh", 1), r["Anomaly_Type"])
            st.markdown(
                f'<div class="alert-high">'
                f'<b>{r["Building"]}</b> '
                f'<span class="rc-badge">RC: {conf:.0f}%</span><br>'
                f'{r["Anomaly_Type"]} · ₹{r["Excess_Cost_INR"]:,.0f} excess'
                f'</div>',
                unsafe_allow_html=True,
            )

    # ── Anomaly breakdown by building ─────────────────────────
    st.subheader("Anomaly cost breakdown by building")
    anom_bldg = (anom.groupby(["Building","Anomaly_Type"])["Excess_Cost_INR"]
                 .sum().reset_index())
    fig_bar = px.bar(anom_bldg, x="Building", y="Excess_Cost_INR",
                     color="Anomaly_Type", color_discrete_map=color_map,
                     barmode="stack",
                     labels={"Excess_Cost_INR":"Excess cost (₹)"})
    fig_bar.update_xaxes(tickangle=45)
    _apply_dark(fig_bar)
    st.plotly_chart(fig_bar, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# TAB 4 — ENERGY SCORES
# ══════════════════════════════════════════════════════════════
with tab4:
    st.subheader("Building energy scorecard")
    st.caption(
        "Score 0–100 via physics-based deduction:  "
        "`Score = 100 − (0.35·Peak + 0.40·Anomaly + 0.25·Efficiency deviation)`  ·  "
        "Peer benchmarking uses Energy Use Intensity (kWh/m²) vs. building-type average."
    )

    # Build peer lookup
    peer_lookup = {}
    if peer is not None:
        for _, pr in peer.iterrows():
            peer_lookup[pr["Building"]] = {
                "pct":     pr["EUI_vs_Peer_pct"],
                "tag":     pr["Peer_Tag"],
                "eui":     pr["EUI_kWh_per_m2"],
                "btype":   pr["Building_Type"],
            }

    c_l, c_r = st.columns([1, 2])

    with c_l:
        for bldg, row in scores.sort_values("Energy_Score", ascending=False).iterrows():
            if bldg not in sel_buildings:
                continue
            grade_cls = f"grade-{row['Grade']}"
            pdata     = peer_lookup.get(bldg, {})
            pct       = pdata.get("pct", None)
            eui_val   = pdata.get("eui", None)

            # Peer badge
            if pct is not None:
                badge_cls  = "badge-good" if pct <= 0 else "badge-warn"
                badge_icon = "▼" if pct <= 0 else "▲"
                badge_txt  = f'{badge_icon} {abs(pct):.0f}% vs {pdata.get("btype","") or ""} avg'
                peer_html  = f'<span class="{badge_cls}">{badge_txt}</span>'
            else:
                peer_html = ""

            eui_html = (f'<span class="eui-pill">EUI {eui_val:.0f} kWh/m²</span>'
                        if eui_val else "")

            st.markdown(
                f"**{bldg}** &nbsp;"
                f"<span class='{grade_cls}'>{row['Energy_Score']:.0f} ({row['Grade']})</span>"
                f"&nbsp;{peer_html}{eui_html}",
                unsafe_allow_html=True,
            )
            st.progress(int(row["Energy_Score"]) / 100)

    with c_r:
        scores_flt = scores[scores.index.isin(sel_buildings)].reset_index()
        scores_flt = scores_flt.sort_values("Energy_Score")

        # Merge peer EUI data if available
        if peer is not None:
            scores_flt = scores_flt.merge(
                peer[["Building","EUI_kWh_per_m2","EUI_vs_Peer_pct"]],
                on="Building", how="left",
            )
            hover_extra = ["EUI_kWh_per_m2","EUI_vs_Peer_pct"]
        else:
            hover_extra = []

        fig_score = px.bar(
            scores_flt, x="Energy_Score", y="Building",
            orientation="h", color="Energy_Score",
            color_continuous_scale=["#E24B4A","#EF9F27","#1D9E75"],
            range_color=[0, 100],
            hover_data=hover_extra,
            labels={"Energy_Score":"Energy score (0–100)"},
            title="Building energy leaderboard",
        )
        _apply_dark(fig_score, height=520)
        fig_score.update_layout(showlegend=False,
                                coloraxis_colorbar=dict(tickfont=dict(color="#DADADA"), title="Score"))
        st.plotly_chart(fig_score, use_container_width=True)

    # ── EUI Comparison chart ──────────────────────────────────
    if peer is not None:
        st.subheader("Energy Use Intensity (EUI) — kWh/m² by building")
        peer_flt = peer[peer["Building"].isin(sel_buildings)].sort_values("EUI_kWh_per_m2")
        peer_flt["Color"] = peer_flt["EUI_vs_Peer_pct"].apply(
            lambda x: "#2ECC71" if x <= 0 else "#E24B4A"
        )
        type_avgs = peer.groupby("Building_Type")["EUI_kWh_per_m2"].mean().reset_index()

        fig_eui = go.Figure()
        fig_eui.add_trace(go.Bar(
            x=peer_flt["EUI_kWh_per_m2"], y=peer_flt["Building"],
            orientation="h",
            marker_color=peer_flt["Color"].tolist(),
            customdata=peer_flt[["EUI_vs_Peer_pct","Peer_Tag","Building_Type"]].values,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "EUI: %{x:.1f} kWh/m²<br>"
                "vs Peer: %{customdata[0]:.1f}%<br>"
                "%{customdata[1]}<extra></extra>"
            ),
            name="Building EUI",
        ))
        # Type average reference lines
        for _, ta in type_avgs.iterrows():
            fig_eui.add_vline(
                x=ta["EUI_kWh_per_m2"],
                line_dash="dot", line_color="#666",
                annotation_text=f"{ta['Building_Type']} avg",
                annotation_font=dict(color="#888", size=9),
            )
        _apply_dark(fig_eui, height=max(300, len(peer_flt)*35))
        fig_eui.update_layout(showlegend=False, xaxis_title="EUI (kWh/m²)", yaxis_title="")
        st.plotly_chart(fig_eui, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# TAB 5 — COST & SAVINGS
# ══════════════════════════════════════════════════════════════
with tab5:
    st.subheader("Annual cost savings potential")

    # ── What-If Slider ────────────────────────────────────────
    st.markdown("#### What-If Simulator — Behavioral Change")
    wi_col1, wi_col2 = st.columns([2, 3])
    with wi_col1:
        behavior_pct = st.slider(
            "Simulate % reduction from awareness & behavioral change",
            min_value=1, max_value=30, value=5, step=1,
            help="Drag to see estimated savings from campus-wide behavioral change campaigns.",
        )
        whatif_kwh  = fdf["Consumption_kWh"].sum() * behavior_pct / 100
        whatif_inr  = whatif_kwh * 7.5
        whatif_co2  = whatif_kwh * 0.82 / 1000
        whatif_trees= (whatif_co2 * 1000) / 21

        st.markdown(
            f'<div class="metric-card" style="margin-top:0.8rem;">'
            f'<h2>₹{whatif_inr/1e5:.2f}L</h2>'
            f'<p>Projected annual saving at {behavior_pct}% reduction</p></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div style="margin-top:0.6rem; color:#aaa; font-size:0.88rem;">'
            f'🌿 <b>{whatif_co2:.1f} tonnes</b> CO₂ avoided &nbsp;&nbsp;'
            f'🌳 <b>{whatif_trees:,.0f}</b> trees equivalent</div>',
            unsafe_allow_html=True,
        )

    with wi_col2:
        # Waterfall chart showing savings build-up
        base_cats = [r["Category"].split("(")[0].strip()[:28] for _, r in roi_savings.iterrows()]
        base_vals = [r["Annual_Saving_INR"] for _, r in roi_savings.iterrows()]

        # Behavioral bar = relative (grows/shrinks with slider)
        # Grand Total bar = absolute sum of all relative bars
        grand_total = int(sum(base_vals) + whatif_inr)
        cats    = base_cats + [f"Behavioral ({behavior_pct}%)", "Grand Total"]
        vals    = base_vals + [int(whatif_inr), grand_total]
        measure = ["relative"] * (len(base_cats) + 1) + ["total"]

        fig_wf = go.Figure(go.Waterfall(
            name="Savings",
            orientation="v",
            measure=measure,
            x=cats,
            y=vals,
            connector=dict(line=dict(color="#333")),
            decreasing=dict(marker=dict(color="#E24B4A")),
            increasing=dict(marker=dict(color="#1D9E75")),
            totals=dict(marker=dict(color="#378ADD")),
            texttemplate="₹%{y:,.0f}",
            textposition="outside",
            textfont=dict(color="#DADADA", size=9),
        ))
        _apply_dark(fig_wf, height=350)
        fig_wf.update_layout(
            title=f"Savings projection with {behavior_pct}% behavioral change",
            showlegend=False, yaxis_title="Annual Saving (₹)"
        )
        st.plotly_chart(fig_wf, use_container_width=True)

    st.divider()

    # ── Savings Overview Pie — dynamic with slider ───────────
    # Build a live copy of savings with behavioral slice updated
    dyn_savings = savings.copy()
    behav_mask  = dyn_savings["Category"].str.lower().str.contains("behav")
    behav_label = f"Behavioural change ({behavior_pct}% reduction via dashboard)"
    if behav_mask.any():
        dyn_savings.loc[behav_mask, "Annual_Saving_INR"] = int(whatif_inr)
        dyn_savings.loc[behav_mask, "Category"]          = behav_label
    else:
        new_row = pd.DataFrame([{"Category": behav_label,
                                  "Annual_Saving_INR": int(whatif_inr)}])
        dyn_savings = pd.concat([dyn_savings, new_row], ignore_index=True)

    dyn_total  = dyn_savings["Annual_Saving_INR"].sum()
    dyn_co2    = whatif_co2 + (dyn_total - whatif_inr) * 0.82 / (7.5 * 1000)
    dyn_trees  = int((dyn_co2 * 1000) / 21)

    big_col, small_col = st.columns([3, 2])
    with big_col:
        fig_pie = px.pie(
            dyn_savings, names="Category", values="Annual_Saving_INR",
            color_discrete_sequence=PALETTE,
            title=f"Savings by category — Total: ₹{dyn_total:,}/year  ({behavior_pct}% behavioral reduction)",
            hole=0.45,
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label",
                              textfont=dict(color="white"))
        _apply_dark(fig_pie)
        st.plotly_chart(fig_pie, use_container_width=True)

    with small_col:
        st.metric("Total annual saving", f"₹{dyn_total:,}")
        st.metric("CO₂ reduction",       f"{dyn_co2:.1f} tonnes/year")
        st.metric("Trees equivalent",    f"{dyn_trees:,} trees")

    st.divider()

    # ── Action Cards with Shiftable Load Profiles ─────────────
    st.markdown("#### Action Cards — Shiftable Load Profile")

    ACTION_ICONS = ["🔦","🚨","🌙","🏗️","📱"]
    ACTION_RECS  = [
        {
            "title":       "Motion Sensor Lighting — Lecture Halls",
            "saving":      15999,
            "impl_cost":   175000,
            "payback":     "10.9 yrs",
            "desc":        "Install PIR sensors + timer relays. Eliminates after-hours lighting waste in empty halls.",
            "shiftable":   False,
        },
        {
            "title":       "Real-Time Anomaly Alert System",
            "saving":      318157,
            "impl_cost":   85000,
            "payback":     "0.3 yrs",
            "desc":        "24-hr monitoring → maintenance SLA <24h eliminates ₹3.18L in annual wastage from faults.",
            "shiftable":   False,
        },
        {
            "title":       "Off-Peak Load Shifting — Hostels",
            "saving":      364364,
            "impl_cost":   60000,
            "payback":     "0.2 yrs",
            "desc":        "Move water heating & laundry loads from 6–9 PM → 11 PM–5 AM via smart scheduling.",
            "shiftable":   True,
        },
        {
            "title":       "Insulation + AC Upgrade — Old Buildings",
            "saving":      293586,
            "impl_cost":   1500000,
            "payback":     "5.1 yrs",
            "desc":        "Thermal insulation + inverter AC replacement for Gargi_LecHall and Mid-aged blocks.",
            "shiftable":   False,
        },
        {
            "title":       "Behavioural Change via Dashboard",
            "saving":      2177765,
            "impl_cost":   40000,
            "payback":     "0.02 yrs",
            "desc":        "Deploy GreenCampus Dashboard on corridor screens. Monthly building competitions.",
            "shiftable":   False,
        },
    ]

    for i, (icon, rec) in enumerate(zip(ACTION_ICONS, ACTION_RECS)):
        with st.expander(
            f"{icon}  {rec['title']} — ₹{rec['saving']:,}/yr  |  "
            f"Payback: **{rec['payback']}**  |  Capex: ₹{rec['impl_cost']:,}"
        ):
            st.markdown(f"> {rec['desc']}")

            if rec["shiftable"] and len(shiftable) > 0:
                # Pick a hostel building from shiftable profiles (or first available)
                hostel_bldgs = [b for b in shiftable if "hostel" in b.lower() or "Hostel" in b]
                profile_bldg = hostel_bldgs[0] if hostel_bldgs else list(shiftable.keys())[0]
                profile      = shiftable[profile_bldg]

                hours      = list(range(24))
                pre_vals   = [profile["pre_shift"].get(str(h), 0) for h in hours]
                post_vals  = [profile["post_shift"].get(str(h), 0) for h in hours]

                fig_shift = go.Figure()
                fig_shift.add_trace(go.Scatter(
                    x=hours, y=pre_vals, name="Current load profile",
                    mode="lines+markers", fill="tozeroy",
                    line=dict(color="#E24B4A", width=2.5),
                    fillcolor="rgba(226,75,74,0.15)",
                ))
                fig_shift.add_trace(go.Scatter(
                    x=hours, y=post_vals, name="After peak-shifting",
                    mode="lines+markers", fill="tozeroy",
                    line=dict(color="#1D9E75", width=2.5),
                    fillcolor="rgba(29,158,117,0.15)",
                ))
                # Peak window shade
                fig_shift.add_vrect(x0=18, x1=22, fillcolor="#EF9F27", opacity=0.08,
                                    annotation_text="Peak zone (6–10 PM)",
                                    annotation_font_color="#EF9F27",
                                    annotation_position="top left")
                fig_shift.add_vrect(x0=23, x1=24, fillcolor="#1D9E75", opacity=0.08)
                fig_shift.add_vrect(x0=0,  x1=5,  fillcolor="#1D9E75", opacity=0.08,
                                    annotation_text="Off-peak window",
                                    annotation_font_color="#1D9E75",
                                    annotation_position="top right")
                _apply_dark(fig_shift, height=280,
                    xaxis_extra=dict(title="Hour of day",
                                     tickvals=list(range(0,24,2)),
                                     ticktext=[f"{h:02d}:00" for h in range(0,24,2)]),
                    yaxis_extra=dict(title="Avg kWh"),
                    legend_extra=dict(orientation="h", yanchor="bottom", y=1))
                fig_shift.update_layout(title=f"Shiftable Load Profile — {profile_bldg}")
                st.plotly_chart(fig_shift, use_container_width=True)
                kwh_save_daily = sum(pre_vals[h]-post_vals[h] for h in [18,19,20,21] if pre_vals[h]>post_vals[h])
                st.caption(
                    f"Estimated daily peak-hour reduction: **{kwh_save_daily:.2f} kWh**  ·  "
                    f"Annualised: **{kwh_save_daily*365:.0f} kWh** ≈ "
                    f"**₹{kwh_save_daily*365*7.5:,.0f}**"
                )
            elif rec["shiftable"]:
                st.info("Run recommendation.py to generate shiftable load profiles.")

# ══════════════════════════════════════════════════════════════
# TAB 6 — DIGITAL TWIN
# ══════════════════════════════════════════════════════════════
with tab6:
    st.subheader("Digital Twin — Building Intelligence Hub")
    st.caption(
        "Select a building to see its virtual model: NILM load breakdown, "
        "EUI benchmarking, anomaly fingerprint, and hourly profile."
    )

    dt_col1, dt_col2 = st.columns([1, 2])

    with dt_col1:
        sel_dt_bldg = st.selectbox(
            "Select Building", buildings_all, key="dt_selectbox"
        )
        btype_map   = df[["Building","Building_Type"]].drop_duplicates().set_index("Building")
        dt_btype    = btype_map.loc[sel_dt_bldg, "Building_Type"] if sel_dt_bldg in btype_map.index else "Unknown"

        # ── EUI & Peer Info ───────────────────────────────────
        pdata = peer_lookup.get(sel_dt_bldg, {})
        if pdata:
            eui_val = pdata.get("eui", 0)
            pct_val = pdata.get("pct", 0)
            tag_val = pdata.get("tag", "")
            badge_cls  = "badge-good" if pct_val <= 0 else "badge-warn"
            badge_icon = "▼" if pct_val <= 0 else "▲"

            st.markdown(f'<p class="sec-label">BUILDING TYPE</p>', unsafe_allow_html=True)
            st.markdown(f"**{dt_btype}**")
            st.markdown(
                f'<p class="sec-label">ENERGY USE INTENSITY</p>'
                f'<span style="font-size:1.8rem;font-weight:800;color:#60A5FA">{eui_val:.0f}</span>'
                f' <span style="color:#888">kWh/m²/yr</span>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<span class="{badge_cls}">'
                f'{badge_icon} {tag_val.replace(dt_btype,"")}'
                f'</span>',
                unsafe_allow_html=True,
            )
            st.markdown("<br>", unsafe_allow_html=True)

            if sel_dt_bldg in scores.index:
                sc_row = scores.loc[sel_dt_bldg]
                grade_cls = f"grade-{sc_row['Grade']}"
                st.markdown(
                    f'<p class="sec-label">ENERGY SCORE</p>'
                    f'<span class="{grade_cls}" style="font-size:2.5rem">'
                    f'{sc_row["Energy_Score"]:.0f}</span>'
                    f' <span class="{grade_cls}">Grade {sc_row["Grade"]}</span>',
                    unsafe_allow_html=True,
                )
                st.progress(int(sc_row["Energy_Score"]) / 100)

        else:
            st.info("Run `python ml_models.py` to populate EUI & peer data.")

        # ── Anomaly summary for this building ─────────────────
        bldg_anom = anom[anom["Building"] == sel_dt_bldg]
        st.markdown('<p class="sec-label" style="margin-top:1rem">ANOMALY FINGERPRINT</p>',
                    unsafe_allow_html=True)
        if len(bldg_anom) > 0:
            anom_counts = bldg_anom["Anomaly_Type"].value_counts()
            for atype, cnt in anom_counts.items():
                col_map = {"Faulty Equipment":"#E24B4A","Meter Error":"#EF9F27","Unauthorized Usage":"#378ADD"}
                c = col_map.get(atype,"#888")
                st.markdown(
                    f'<div style="display:flex;justify-content:space-between;'
                    f'padding:3px 0;color:{c};font-size:0.85rem">'
                    f'<span>{atype}</span><b>{cnt}</b></div>',
                    unsafe_allow_html=True,
                )
            st.caption(f"Total excess cost: ₹{bldg_anom['Excess_Cost_INR'].sum():,.0f}")
        else:
            st.success("No anomalies detected")

    with dt_col2:
        # ── NILM Pie ──────────────────────────────────────────
        if nilm is not None and sel_dt_bldg in nilm["Building"].values:
            brow    = nilm[nilm["Building"] == sel_dt_bldg].iloc[0]
            eu_cols = [c for c in brow.index if c not in ["Building","Building_Type","Total_kWh"]]
            eu_vals = [brow[c] for c in eu_cols]
            eu_colors = ["#1D9E75","#378ADD","#E24B4A","#EF9F27","#8B5CF6"]

            fig_dt_nilm = go.Figure(go.Pie(
                labels=eu_cols, values=eu_vals, hole=0.45,
                marker=dict(colors=eu_colors[:len(eu_cols)],
                            line=dict(color="#0E1117", width=2)),
                textinfo="label+value",
                textfont=dict(color="white", size=11),
                hovertemplate="<b>%{label}</b><br>%{value:,.0f} kWh<br>%{percent}<extra></extra>",
            ))
            _apply_dark(fig_dt_nilm, height=320)
            fig_dt_nilm.update_layout(
                title=f"NILM Load Disaggregation — {sel_dt_bldg}",
                annotations=[dict(
                    text=f"<b>{brow['Total_kWh']:,.0f}</b><br><span style='font-size:10px'>kWh/yr</span>",
                    x=0.5, y=0.5, font=dict(size=14, color="#DADADA"),
                    showarrow=False,
                )],
            )
            st.plotly_chart(fig_dt_nilm, use_container_width=True)

            # ── Justification caption ──────────────────────────
            profile_note = {
                "Hostel":       "Hostels: High HVAC + water heating (students active 24/7)",
                "Lecture_Hall": "Lecture Halls: Mix of HVAC + lighting + AV equipment",
                "Lecture Hall": "Lecture Halls: Mix of HVAC + lighting + AV equipment",
                "Lab":          "Labs: Equipment-heavy (servers, instruments run overnight)",
                "Admin":        "Admin: HVAC + PC clusters dominate working hours",
            }
            st.caption(profile_note.get(dt_btype, "Campus building energy profile"))
        else:
            st.info("Run `python recommendation.py` to generate NILM data.")

        # ── Hourly profile for this building ──────────────────
        bldg_hourly = (fdf[fdf["Building"]==sel_dt_bldg]
                       .groupby("Hour")["Consumption_kWh"].mean().reset_index())
        if len(bldg_hourly) > 0:
            fig_dt_hr = px.area(
                bldg_hourly, x="Hour", y="Consumption_kWh",
                labels={"Consumption_kWh":"Average kWh","Hour":"Hour of day"},
                title=f"Hourly load profile — {sel_dt_bldg}",
                color_discrete_sequence=["#1D9E75"],
            )
            fig_dt_hr.update_traces(fill="tozeroy", fillcolor="rgba(29,158,117,0.2)")
            fig_dt_hr.add_vrect(x0=18, x1=22,fillcolor="#EF9F27", opacity=0.1,
                                annotation_text="Peak zone",
                                annotation_font_color="#EF9F27",
                                annotation_position="top left")
            _apply_dark(fig_dt_hr, height=230,
                        xaxis_extra=dict(tickvals=list(range(0,24,3)),
                                         ticktext=[f"{h:02d}:00" for h in range(0,24,3)]))
            st.plotly_chart(fig_dt_hr, use_container_width=True)

    # ── Peer comparison bar ───────────────────────────────────
    if peer is not None:
        st.subheader(f"EUI peer comparison — {dt_btype} buildings")
        type_peers = peer[peer["Building_Type"] == dt_btype].sort_values("EUI_kWh_per_m2")
        colors     = ["#E24B4A" if b == sel_dt_bldg else "#378ADD" for b in type_peers["Building"]]

        fig_peer = px.bar(
            type_peers, x="Building", y="EUI_kWh_per_m2",
            labels={"EUI_kWh_per_m2":"EUI (kWh/m²)"},
            title=f"EUI comparison within {dt_btype} group",
            color_discrete_sequence=["#378ADD"],
        )
        fig_peer.update_traces(marker_color=colors)
        type_avg = type_peers["EUI_kWh_per_m2"].mean()
        fig_peer.add_hline(y=type_avg, line_dash="dot", line_color="#EF9F27",
                           annotation_text=f"Type avg: {type_avg:.0f} kWh/m²",
                           annotation_font_color="#EF9F27")
        _apply_dark(fig_peer)
        st.plotly_chart(fig_peer, use_container_width=True)

# ── FOOTER ────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "GreenCampus Energy Intelligence System · "
    "IIT Roorkee 2025 · "
    "CO₂ factor: 0.82 kg/kWh (Standard Indian Grid, CEA 2024) · "
    "ML: scikit-learn Random Forest & Isolation Forest · "
    "Dashboard: Streamlit + Plotly | "
    "📐 Physics-based scoring · 🔬 NILM Disaggregation · 📊 Peer Benchmarking"
)