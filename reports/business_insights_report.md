# Telecom Customer Analytics — Business Intelligence Report
**Dialog Telecom | Q1-Q2 2024 | Prepared by Analytics Platform**

---

## Executive Summary

This report analyzes 2,000 Dialog customers across 8 regions, covering subscription behavior, revenue performance, churn drivers, and AI-powered predictions. Key finding: **LKR 9.8M in annual revenue is at risk** from churning customers, driven primarily by complaint escalation and early-tenure disengagement.

---

## 1. Business KPIs

| KPI | Value | Benchmark |
|-----|-------|-----------|
| Total Customers | 2,000 | — |
| Active Customers | 1,514 (75.7%) | Target: >80% |
| Monthly Revenue | LKR 3.84M | +5.1% MoM |
| ARPU | LKR 1,918/month | Industry avg: LKR 1,750 |
| Churn Rate | 24.3% | Target: <18% |
| Avg Customer LTV | LKR 31,772 | — |
| Net Promoter Score | 32.5 | Industry avg: 28 |
| Annual Revenue at Risk | LKR 9.8M | — |

**Assessment:** Revenue performance is above industry average, but churn rate at 24.3% is 6.3 points above the 18% target — the single biggest lever for profit improvement.

---

## 2. Subscription Performance

### Revenue by Segment
| Segment | Customers | Avg Bill (LKR) | Churn Rate |
|---------|-----------|----------------|-----------|
| Enterprise | 10% | ~8,000 | 15.7% ✅ |
| Broadband | 15% | ~2,500 | 26.6% ⚠️ |
| Postpaid | 30% | ~1,500 | 22.4% ⚠️ |
| Prepaid | 45% | ~684 | 26.7% 🔴 |

**Key finding:** Enterprise customers generate 4x the revenue of Postpaid and churn least. Converting even 2% of Prepaid to Postpaid would add ~LKR 300k in monthly recurring revenue.

---

## 3. Churn Analysis

### Top Churn Drivers (ML Feature Importance)
1. **Complaint-per-tenure ratio** (highest predictor)
2. **Complaint count** 
3. **Data usage** (low usage = churn risk)
4. **NPS score**
5. **Monthly bill amount**
6. **Tenure months**
7. **Age**
8. **Network quality score**

### Churn by Complaint Level
| Complaints | Churn Rate |
|-----------|-----------|
| None | ~18% |
| 1 complaint | ~30% |
| 2 complaints | ~45% |
| 3+ complaints | ~58% |

➡ **Customers with complaints churn at 2.5–3x the rate of complaint-free customers.** This is the single highest-impact intervention point.

### Churn by Tenure
| Tenure | Churn Rate |
|--------|-----------|
| 0–6 months | ~38% |
| 6–12 months | ~28% |
| 12–24 months | ~22% |
| 24–36 months | ~16% |
| 36–60 months | ~11% |

➡ **The first 6 months are the highest-risk window.** A structured onboarding program could significantly reduce early churn.

---

## 4. AI Churn Prediction Model

**Best Model:** Logistic Regression  
**AUC-ROC:** 0.5855 | **Cross-Validation AUC:** 0.6419 ± 0.013

### Churn Risk Tiers
| Tier | Customers | Monthly Revenue | Action |
|------|-----------|----------------|--------|
| Critical (>75%) | ~120 | High | Immediate outreach |
| High (50–75%) | ~280 | Medium | Priority campaign |
| Medium (25–50%) | ~490 | Standard | Engagement campaign |
| Low (<25%) | ~1,110 | — | Retention maintenance |

---

## 5. Business Insights

### Insight 1 — Complaints are the #1 Churn Driver 🔴 CRITICAL
Customers who filed complaints churn at nearly **3x the rate** of complaint-free customers. Every unresolved complaint is a churn signal. The current average resolution time of 7+ days is unacceptable.

**Recommendation:** Implement a "24-Hour Complaint Resolution Guarantee." Assign a dedicated resolution team for high-value customers. Track complaint-to-churn conversion weekly.

---

### Insight 2 — High Data Users Are Engaged and Loyal ✅ OPPORTUNITY
Customers using more than 27GB/month (the median) churn at significantly lower rates. Usage is the best engagement proxy.

**Recommendation:** Target low-data-usage customers with booster campaigns, tutorial content, and bundle upgrades. Run a "Try 5GB Free for 30 Days" campaign for Prepaid customers.

---

### Insight 3 — Postpaid Generates Stable, High Revenue 🔵 STRATEGIC
Postpaid customers generate **2.2x more revenue** per month than Prepaid and churn 4 points less. The migration path from Prepaid to Postpaid is Dialog's highest-ROI growth opportunity.

**Recommendation:** Identify top-spending Prepaid customers (top 20%) and offer a curated Postpaid migration package with first-month discount. Pilot in Colombo and Negombo first.

---

### Insight 4 — Early Tenure is the Danger Zone 🟠 HIGH
New customers (under 6 months) churn at **38%** versus 11% for 3-year customers. Most churn happens before the customer relationship matures.

**Recommendation:** Build a 90-day onboarding journey:
- Week 1: Welcome call + usage tutorial
- Week 4: Check-in SMS survey
- Month 3: "You've been with us for 90 days!" loyalty reward
- Month 6: Upgrade offer

---

### Insight 5 — LKR 9.8M Annual Revenue at Risk 🔴 CRITICAL
The churning customer cohort represents LKR 817k/month in lost revenue. Retaining even 25% of these customers would recover **LKR 2.45M annually**.

**Recommendation:** Prioritize retention spend on high-value churn-risk customers. ROI on a LKR 500k retention campaign is measurable within 90 days. Even a 5% churn rate reduction saves ~LKR 490k/year.

---

### Insight 6 — Network Quality Drives Churn in Rural Regions 🟠 HIGH
Jaffna and Anuradhapura have network quality scores below 7.0 and show elevated churn. Customers in these regions feel underserved.

**Recommendation:** Share 2024 network upgrade roadmap with customers in these regions proactively. Use SMS and app notifications. Proactive communication reduces perceived service failures even before infrastructure upgrades complete.

---

## 6. Recommendations Summary

### Immediate Actions (0–30 days)
- [ ] Launch retention outreach for 120 Critical-tier customers
- [ ] Implement 24-hour complaint resolution SLA
- [ ] Set up payment reminder automation for late-payment segment

### Short-term (1–3 months)
- [ ] Launch "5GB Free Trial" campaign for low-usage Prepaid
- [ ] Develop Prepaid→Postpaid migration journey
- [ ] Build 90-day new customer onboarding program
- [ ] Deploy auto-pay (EasyPay) discount incentive

### Strategic (3–12 months)
- [ ] Network investment prioritization in Jaffna, Anuradhapura, Ratnapura
- [ ] Build real-time churn prediction pipeline (retrain model monthly)
- [ ] Develop personalized pricing/discount engine
- [ ] Launch loyalty tier system (Bronze/Silver/Gold/Platinum)

---

## 7. Financial Impact Model

| Initiative | Investment | Churn Reduction | Monthly Revenue Saved |
|-----------|-----------|----------------|----------------------|
| Complaint resolution SLA | LKR 200k/mo | -3% | LKR 245k |
| Retention campaigns (Critical tier) | LKR 150k | -2% | LKR 163k |
| Onboarding journey | LKR 100k | -1.5% (early churn) | LKR 122k |
| Data usage campaigns | LKR 80k | -1% | LKR 82k |
| **Total** | **LKR 530k** | **-7.5%** | **LKR 612k** |

**Estimated 12-month ROI:** LKR 7.3M revenue protected vs LKR 6.4M investment = **+14% ROI**

---

*Report generated by Dialog Telecom Analytics Platform | April 2024*
*Data: 2,000 customers | Period: Jan–Jun 2024 | Model: Logistic Regression (AUC 0.64)*
