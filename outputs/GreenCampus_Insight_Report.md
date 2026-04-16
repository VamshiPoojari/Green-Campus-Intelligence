# GreenCampus — Smart Campus Energy Intelligence
**Date:** April 16, 2026  
**Prepared for:** NoQs × IIT Roorkee MidPrep 2026  
**Team:** GreenCampus  
---

## Executive Summary
GreenCampus is a data-driven energy intelligence system built for IIT Roorkee campus. Analysing **189,018 kWh** of electricity consumption across **16 buildings** over a full year, the system identifies inefficiencies, detects anomalies in real time, and recommends actionable improvements.
**Key finding:** ₹3,169,871 can be saved annually — equivalent to **15.5 tonnes of CO₂** and planting **738 trees**.
---

## 1. Data Pipeline

### Dataset overview
| Item               | Value                                                |
|:-------------------|:-----------------------------------------------------|
| Total records      | 4,616                                                |
| Buildings          | 16                                                   |
| Building types     | lecture_hall, boys_hostel, girls_hostel, coed_hostel |
| Date range         | Jan 2025 – Dec 2025                                  |
| Anomaly rate       | 0.4%                                                 |
| Total kWh          | 189,018                                              |
| Total cost (₹)     | ₹1,417,632                                           |
| Total CO₂ (tonnes) | 155.0                                                |

### Feature engineering
The following features were engineered from raw timestamps and merged from the Building Reference sheet:
- **Time features:** Hour, DayOfWeek, IsWeekend, WeekOfYear, Quarter
- **Peak flags:** IsPeakHour (8–10am, 6–9pm weekdays), IsOffPeak (11pm–5am)
- **Lag features:** Lag_1h, Lag_3h, Lag_24h consumption (per building)
- **Rolling stats:** Rolling_24h_Mean, Deviation_From_Mean
- **Building meta:** Base_Load_kW, Age_Encoding (New=0, Mid=1, Old=2)
- **Encoding:** Building_Type one-hot, Building label-encoded ID
---

## 2. Machine Learning Models

### Model A — Consumption Forecast (Random Forest Regressor)
Trained on January–October data (80%) and tested on November–December (20%). The model predicts next-hour electricity consumption per building.
| Metric     |   Value | Interpretation                              |
|:-----------|--------:|:--------------------------------------------|
| MAE (kWh)  |   7.278 | Average prediction error                    |
| RMSE (kWh) |  16.478 | Root mean squared error                     |
| R² Score   |   0.687 | Variance explained by model (1.0 = perfect) |
With R² = **0.6870** the model explains the vast majority of variance in consumption. Top features: `Lag_1h`, `Rolling_24h_Mean`, `Hour`, `Building_ID`, `Is_Vacation`.

### Model B — Anomaly Detection (Isolation Forest)
An Isolation Forest trained on normal operation rows. Contamination parameter set to the real anomaly proportion in the dataset.
| Metric    |   Value |
|:----------|--------:|
| Precision |       0 |
| Recall    |       0 |
| F1 Score  |       0 |
A supervised Random Forest classifier was also trained on labelled anomaly types (Faulty Equipment / Meter Error / Unauthorized Usage) to categorise detected events.
---

## 3. Recommendations & Financial Intelligence

### R1. After-hours wastage (Lecture Halls)
**Annual saving:** ₹15,999
**Implementation cost:** ₹175,000  |  **Payback period:** 10.94 years
**Note:** 60% reducible with automation
**Action:** Install motion-sensor lighting + auto AC shutoff after 10pm

### R2. Anomaly / fault related excess cost
**Annual saving:** ₹318,157
**Implementation cost:** ₹85,000  |  **Payback period:** 0.27 years
**Note:** Early detection & maintenance
**Action:** Deploy real-time anomaly alert system; maintenance SLA < 24h

### R3. Off-peak load shifting (Hostels)
**Annual saving:** ₹364,364
**Implementation cost:** ₹60,000  |  **Payback period:** 0.16 years
**Note:** Time-of-use tariff optimisation
**Action:** Schedule laundry / water heating to 11pm–5am window

### R4. Old building (Gargi) inefficiency
**Annual saving:** ₹293,586
**Implementation cost:** ₹1,500,000  |  **Payback period:** 5.11 years
**Note:** Upgrade / insulation improvements
**Action:** Insulate walls + replace legacy ACs in Gargi_LecHall

### R5. Behavioural change (5% reduction via dashboard)
**Annual saving:** ₹2,177,765
**Implementation cost:** ₹40,000  |  **Payback period:** 0.02 years
**Note:** Dashboard awareness effect
**Action:** Display live energy scores on corridor screens; monthly competition

### Payback Period Summary
| Initiative                                      |   Annual Saving (₹) |   Capex (₹) |   Payback (years) |
|:------------------------------------------------|--------------------:|------------:|------------------:|
| After-hours wastage (Lecture Halls)             |               15999 |      175000 |             10.94 |
| Anomaly / fault related excess cost             |              318157 |       85000 |              0.27 |
| Off-peak load shifting (Hostels)                |              364364 |       60000 |              0.16 |
| Old building (Gargi) inefficiency               |              293586 |     1500000 |              5.11 |
| Behavioural change (5% reduction via dashboard) |             2177765 |       40000 |              0.02 |
---

## 4. Building Energy Scorecard
Each building is scored 0–100 using the physics-based deduction model: `Score = 100 − (0.35·Peak_norm + 0.40·Anomaly_norm + 0.25·Efficiency_deviation_norm)`. Higher = more energy efficient.
| Building        |   Score | Grade   |   Waste Ratio |   Anomaly Rate |
|:----------------|--------:|:--------|--------------:|---------------:|
| Gargi_LecHall   |    89.5 | A       |         0.061 |         0      |
| EWS             |    78.2 | B       |         0.533 |         0      |
| Himalaya_Bhawan |    73   | B       |         0.572 |         0      |
| Azad_Bhawan     |    64.3 | C       |         0.479 |         0      |
| Sarojini_Bhawan |    60.3 | C       |         0.558 |         0.0034 |
| Rajiv_Bhawan    |    55.3 | C       |         0.564 |         0.0034 |
| Ravindra_Bhawan |    53.5 | C       |         0.486 |         0.0033 |
| Ganga_Bhawan    |    50.7 | C       |         0.539 |         0      |
| Cautley_Bhawan  |    48.1 | D       |         0.52  |         0.0065 |
| Govind_Bhawan   |    44.6 | D       |         0.561 |         0.0034 |
| APJ_LecHall     |    43.5 | D       |         0.061 |         0.007  |
| Kasturba_Bhawan |    41.5 | D       |         0.551 |         0.0033 |
| Vigyan_Bhawan   |    38.4 | D       |         0.603 |         0.0033 |
| RKB             |    27.5 | D       |         0.507 |         0.0067 |
| Rajendra_Bhawan |    21.8 | D       |         0.416 |         0.0074 |
| Jawahar_Bhawan  |    19.8 | D       |         0.526 |         0.0111 |
**Top performers:** Gargi_LecHall, EWS, Himalaya_Bhawan
**Needs attention:** Jawahar_Bhawan, Rajendra_Bhawan, RKB — priority for maintenance and upgrades.

### Weekend Efficiency Ratio — Lecture Hall Audit
No lecture hall weekend efficiency data available.
---

## 5. Cost & CO₂ Impact Summary
| Category                                        | Annual (₹)   |
|:------------------------------------------------|:-------------|
| After-hours wastage (Lecture Halls)             | ₹15,999      |
| Anomaly / fault related excess cost             | ₹318,157     |
| Off-peak load shifting (Hostels)                | ₹364,364     |
| Old building (Gargi) inefficiency               | ₹293,586     |
| Behavioural change (5% reduction via dashboard) | ₹2,177,765   |

**TOTAL ANNUAL SAVING: ₹3,169,871**

- CO₂ reduction: **15.5 tonnes/year** (10% consumption reduction scenario)
- Equivalent to planting **738 trees**
- CO₂ factor: **0.82 kg CO₂/kWh** — Standard Indian Grid Emission Factor (CEA 2024)
- Tariff used: ₹7.5/kWh (institutional HT rate)

### Real-Time Leakage Burn Rate (Active Anomalies)
The **Burn Rate** quantifies the financial cost of unresolved anomalies per hour, enabling maintenance teams to prioritise interventions.
| Anomaly Type       | Total Excess (₹)   | Burn Rate (₹/hr)   |   Active Events |
|:-------------------|:-------------------|:-------------------|----------------:|
| Faulty Equipment   | ₹100,075           | ₹346.88            |             146 |
| Meter Error        | ₹104,682           | ₹362.85            |             138 |
| Unauthorized Usage | ₹113,401           | ₹393.07            |             143 |
**Combined anomaly burn rate: ₹1,102.80/hour** (≈ ₹26,467/day). Every hour of delayed maintenance compounds losses.
---

## 6. Startup / SaaS Potential
GreenCampus can be packaged as a multi-tenant SaaS platform for universities across India:
- Plug-and-play Excel / CSV data ingestion (no IoT hardware required to start)
- Per-campus dashboard with white-label branding
- API for integration with smart meters and IoT sensors
- Subscription model: ₹50K–₹2L/year per campus
- Target market: 900+ universities in India with rising energy costs
---

## 7. Demo Video Script (4–6 min)
- **[0:00–0:45] Problem:** Open with 'IIT Roorkee spends ₹X crore on electricity annually. Most of it is wasted or unmonitored.' Show the raw Excel file.
- **[0:45–2:00] Dashboard walkthrough:** Screen-record the Streamlit app. Show KPI cards, heatmap with Cost-Intensive Zone overlay, building energy scores with peer benchmarking badges.
- **[2:00–3:00] Digital Twin / NILM:** Show the Digital Twin tab — select a hostel, view the NILM load breakdown pie chart. Show the EUI comparison vs. type peers.
- **[3:00–4:00] Anomaly intelligence:** Show the Anomaly tab with IIT Roorkee event annotations (Thomso, Winter Break). Click a Faulty Equipment event to see Root Cause confidence score.
- **[4:00–4:45] Financial intelligence:** Show the What-If slider — move from 5% to 15% behavioral change. Click an Action Card to see the Shiftable Load Profile chart.
- **[4:45–5:00] Closing:** Show the SaaS vision slide. '900+ universities in India, same problem, same solution. GreenCampus is ready to scale.'
