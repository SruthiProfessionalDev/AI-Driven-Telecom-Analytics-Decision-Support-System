# 📡 Telecom Customer Analytics & AI Decision Dashboard

A complete end-to-end telecom analytics platform simulating a Dialog-like telecom company.
Built for: Data Analyst / Business Intelligence roles.

---

## 🏗️ Project Structure

```
telecom_analytics/
├── data/
│   ├── generate_data.py          # Synthetic data generator
│   ├── customers_master.csv      # Raw customer dataset (2,000 customers)
│   ├── customers_enriched.csv    # With segments & risk bands
│   ├── customers_with_predictions.csv  # With ML churn predictions
│   ├── monthly_snapshots.csv     # 6-month time series
│   ├── monthly_trend.csv         # KPI trend data
│   └── analytics_output.json     # KPIs, insights, recommendations
│
├── notebooks/
│   └── analytics_engine.py       # EDA, KPIs, segmentation, insights
│
├── models/
│   ├── churn_model.py            # ML pipeline (LR + DT + RF)
│   ├── best_model.pkl            # Saved model
│   ├── model_metrics.json        # Evaluation results
│   └── feature_importance.json   # Feature rankings
│
├── dashboard/
│   └── app.py                    # Streamlit interactive dashboard
│
├── reports/
│   └── business_insights_report.md  # Full BI report with recommendations
│
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate Data
```bash
cd telecom_analytics
python data/generate_data.py
```

### 3. Run Analytics Engine
```bash
python notebooks/analytics_engine.py
```

### 4. Train ML Models
```bash
python models/churn_model.py
```

### 5. Launch Dashboard
```bash
streamlit run dashboard/app.py
```

---

## 📊 What's Inside

### Data Layer
- 2,000 simulated telecom customers with realistic Sri Lanka-inspired data
- Features: subscription type, data usage, call minutes, recharge amount, complaints, NPS, region
- 6-month time series for trend analysis

### Business KPIs
| KPI | Value |
|-----|-------|
| Monthly Revenue | LKR 3.84M |
| Active Customers | 1,514 (75.7%) |
| Churn Rate | 24.3% |
| ARPU | LKR 1,918 |
| Customer LTV | LKR 31,772 |
| Revenue at Risk | LKR 9.8M/year |

### ML Models
- **Logistic Regression** (Best AUC: 0.5855, CV AUC: 0.64)
- **Decision Tree** (interpretable rules)
- **Random Forest** (feature importance)
- Predicts churn probability per customer
- Assigns risk tier: Low / Medium / High / Critical

### Dashboard Pages
1. 📊 **Executive Dashboard** — Revenue, KPIs, trends
2. 👥 **Customer Segments** — Subscription, tenure, usage analysis
3. 🤖 **Churn Prediction** — ML results, risk tiers, top churn customers
4. 💡 **Insights & Actions** — AI-generated insights with recommendations
5. 🔍 **Customer Lookup** — Individual 360° customer view

### Key Business Insights
- Customers with complaints churn at **2.5–3x the rate** of complaint-free customers
- High data users (>27GB/month) show significantly lower churn
- Postpaid generates **2.2x more revenue** per customer than Prepaid
- New customers (0–6 months) churn at **38%** — highest risk window
- **LKR 9.8M/year in revenue is at risk** from churn

---

## 🔧 Tech Stack

| Layer | Technology |
|-------|-----------|
| Data Processing | Python, pandas, numpy |
| Machine Learning | scikit-learn (LR, DT, Random Forest) |
| Dashboard | Streamlit + Plotly |
| Data Format | CSV + JSON |
| Reporting | Markdown |

---

## 📈 For Your Portfolio / Interview

**This project demonstrates:**
- ✅ End-to-end data pipeline (generation → cleaning → analysis → ML → dashboard)
- ✅ Business KPI design and measurement
- ✅ Customer segmentation and cohort analysis
- ✅ Machine learning (churn prediction with 3 models + evaluation)
- ✅ Interactive dashboarding (Streamlit)
- ✅ Business insight generation and storytelling
- ✅ Actionable recommendations tied to financial impact
- ✅ Telecom domain knowledge (ARPU, CLV, churn, NPS)

**Maps directly to job responsibilities:**
- "Data analysis & business metrics" ✅ KPI engine
- "Growth tracking" ✅ Monthly revenue trends
- "AI/ML" ✅ Churn prediction pipeline
- "Dashboards & reporting" ✅ 5-page Streamlit dashboard
- "Campaign insights" ✅ Segment targeting recommendations
- "Decision making" ✅ Prioritized action plans with ROI

---

*Built as a portfolio project for a Telecom Business Analyst / Data Analyst role.*
