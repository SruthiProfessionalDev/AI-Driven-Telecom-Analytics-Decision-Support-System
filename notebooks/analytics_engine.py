"""
Telecom Customer Analytics — EDA & KPI Engine
Run after generate_data.py
"""

import pandas as pd
import numpy as np
import json
import os

# ──────────────────────────────────────────────────────────────────────────────
# Load data
# ──────────────────────────────────────────────────────────────────────────────
def load_data():
    df = pd.read_csv('data/customers_master.csv', parse_dates=['join_date'])
    monthly = pd.read_csv('data/monthly_snapshots.csv', parse_dates=['join_date'])
    return df, monthly


# ──────────────────────────────────────────────────────────────────────────────
# KPI Calculations
# ──────────────────────────────────────────────────────────────────────────────
def calculate_kpis(df, monthly):
    kpis = {}

    # Total customers
    kpis['total_customers'] = len(df)
    kpis['active_customers'] = int((df['churned'] == 0).sum())
    kpis['churned_customers'] = int(df['churned'].sum())

    # Revenue KPIs
    kpis['monthly_revenue_lkr'] = round(df['final_bill_lkr'].sum(), 2)
    kpis['avg_revenue_per_user'] = round(df['final_bill_lkr'].mean(), 2)
    kpis['total_annual_revenue_est'] = round(kpis['monthly_revenue_lkr'] * 12, 2)

    # Churn KPIs
    kpis['overall_churn_rate'] = round(df['churned'].mean() * 100, 2)
    kpis['churn_rate_prepaid']    = round(df[df['subscription_type'] == 'Prepaid']['churned'].mean() * 100, 2)
    kpis['churn_rate_postpaid']   = round(df[df['subscription_type'] == 'Postpaid']['churned'].mean() * 100, 2)
    kpis['churn_rate_broadband']  = round(df[df['subscription_type'] == 'Broadband']['churned'].mean() * 100, 2)
    kpis['churn_rate_enterprise'] = round(df[df['subscription_type'] == 'Enterprise']['churned'].mean() * 100, 2)

    # Usage KPIs
    kpis['avg_data_usage_gb']    = round(df['data_usage_gb'].mean(), 2)
    kpis['avg_call_minutes']     = round(df['call_minutes'].mean(), 1)
    kpis['pct_roaming_users']    = round(df['roaming_used'].mean() * 100, 2)
    kpis['avg_complaints']       = round(df['complaint_count'].mean(), 2)

    # Customer Lifetime Value (simplified)
    # CLV = ARPU × avg_tenure × (1 - churn_rate)
    avg_tenure = df['tenure_months'].mean()
    monthly_arpu = kpis['avg_revenue_per_user']
    kpis['avg_clv_lkr'] = round(monthly_arpu * avg_tenure * (1 - kpis['overall_churn_rate'] / 100), 2)

    # NPS
    kpis['avg_nps'] = round(df['nps_score'].mean(), 2)
    promoters  = (df['nps_score'] >= 8).sum()
    detractors = (df['nps_score'] <= 4).sum()
    kpis['net_promoter_score'] = round((promoters - detractors) / len(df) * 100, 1)

    # Revenue at risk from churn
    churned_df = df[df['churned'] == 1]
    kpis['monthly_revenue_at_risk'] = round(churned_df['final_bill_lkr'].sum(), 2)
    kpis['annual_revenue_at_risk']  = round(kpis['monthly_revenue_at_risk'] * 12, 2)

    return kpis


# ──────────────────────────────────────────────────────────────────────────────
# Segment Analysis
# ──────────────────────────────────────────────────────────────────────────────
def segment_analysis(df):
    results = {}

    # By subscription type
    by_sub = df.groupby('subscription_type').agg(
        count=('customer_id', 'count'),
        churn_rate=('churned', 'mean'),
        avg_revenue=('final_bill_lkr', 'mean'),
        avg_data=('data_usage_gb', 'mean'),
        avg_calls=('call_minutes', 'mean'),
        avg_complaints=('complaint_count', 'mean'),
        avg_nps=('nps_score', 'mean'),
        avg_tenure=('tenure_months', 'mean'),
    ).round(2)
    results['by_subscription'] = by_sub.to_dict()

    # By region
    by_region = df.groupby('region').agg(
        count=('customer_id', 'count'),
        churn_rate=('churned', 'mean'),
        avg_revenue=('final_bill_lkr', 'mean'),
        avg_complaints=('complaint_count', 'mean'),
        avg_nps=('nps_score', 'mean'),
        avg_network_quality=('network_quality_score', 'mean'),
    ).round(2)
    results['by_region'] = by_region.to_dict()

    # High-value vs low-value customers
    threshold = df['final_bill_lkr'].quantile(0.75)
    df['value_segment'] = np.where(df['final_bill_lkr'] >= threshold, 'High Value', 'Standard')
    by_value = df.groupby('value_segment').agg(
        count=('customer_id', 'count'),
        churn_rate=('churned', 'mean'),
        avg_revenue=('final_bill_lkr', 'mean'),
        avg_complaints=('complaint_count', 'mean'),
    ).round(2)
    results['by_value'] = by_value.to_dict()

    # Complaint impact
    df['complaint_segment'] = pd.cut(df['complaint_count'],
                                      bins=[-1, 0, 1, 2, 10],
                                      labels=['None', '1', '2', '3+'])
    by_complaint = df.groupby('complaint_segment').agg(
        count=('customer_id', 'count'),
        churn_rate=('churned', 'mean'),
        avg_revenue=('final_bill_lkr', 'mean'),
    ).round(3)
    results['complaint_impact'] = by_complaint.to_dict()

    return results, df


# ──────────────────────────────────────────────────────────────────────────────
# Monthly Revenue Trend
# ──────────────────────────────────────────────────────────────────────────────
def monthly_trends(monthly):
    trend = monthly.groupby('month').agg(
        total_revenue=('final_bill_lkr', 'sum'),
        active_users=('customer_id', 'nunique'),
        avg_data_usage=('data_usage_gb', 'mean'),
        avg_arpu=('final_bill_lkr', 'mean'),
        total_complaints=('complaint_count', 'sum'),
    ).round(2).reset_index()
    trend['month_label'] = pd.to_datetime(trend['month']).dt.strftime('%b %Y')
    return trend


# ──────────────────────────────────────────────────────────────────────────────
# Churn Risk Scoring
# ──────────────────────────────────────────────────────────────────────────────
def churn_risk_bands(df):
    df = df.copy()
    df['risk_band'] = pd.cut(
        df['churn_probability'],
        bins=[0, 0.25, 0.50, 0.75, 1.0],
        labels=['Low Risk', 'Medium Risk', 'High Risk', 'Critical']
    )
    risk_summary = df.groupby('risk_band', observed=True).agg(
        count=('customer_id', 'count'),
        avg_revenue=('final_bill_lkr', 'mean'),
        total_revenue=('final_bill_lkr', 'sum'),
        avg_complaints=('complaint_count', 'mean'),
        churned_count=('churned', 'sum'),
    ).round(2)
    return risk_summary, df


# ──────────────────────────────────────────────────────────────────────────────
# Business Insights Generator
# ──────────────────────────────────────────────────────────────────────────────
def generate_insights(df, kpis, segments):
    insights = []

    # Insight 1: Complaint churn multiplier
    no_complaint_churn  = df[df['complaint_count'] == 0]['churned'].mean()
    has_complaint_churn = df[df['complaint_count'] > 0]['churned'].mean()
    multiplier = has_complaint_churn / no_complaint_churn if no_complaint_churn > 0 else 0

    insights.append({
        'category': 'Churn Driver',
        'insight': f'Customers with complaints churn at {has_complaint_churn:.1%} vs {no_complaint_churn:.1%} for complaint-free customers — a {multiplier:.1f}x higher rate.',
        'severity': 'Critical',
        'recommendation': 'Deploy proactive complaint resolution within 24 hours. Track complaint-to-churn pipeline weekly.'
    })

    # Insight 2: High data users retention
    high_data = df[df['data_usage_gb'] > df['data_usage_gb'].median()]
    low_data  = df[df['data_usage_gb'] <= df['data_usage_gb'].median()]
    insights.append({
        'category': 'Retention',
        'insight': f'High data users (>{df["data_usage_gb"].median():.0f}GB/month) churn at {high_data["churned"].mean():.1%} vs {low_data["churned"].mean():.1%} for low users.',
        'severity': 'Opportunity',
        'recommendation': 'Target low-data-usage customers with data booster campaigns. Engagement drops before churn.'
    })

    # Insight 3: Postpaid revenue stability
    postpaid_rev = df[df['subscription_type'] == 'Postpaid']['final_bill_lkr'].mean()
    prepaid_rev  = df[df['subscription_type'] == 'Prepaid']['final_bill_lkr'].mean()
    insights.append({
        'category': 'Revenue',
        'insight': f'Postpaid customers generate LKR {postpaid_rev:,.0f}/month on average vs LKR {prepaid_rev:,.0f} for prepaid — {postpaid_rev/prepaid_rev:.1f}x more revenue per customer.',
        'severity': 'Strategic',
        'recommendation': 'Develop prepaid-to-postpaid migration campaigns with incentives for top prepaid spenders.'
    })

    # Insight 4: Short tenure churn
    new_customers = df[df['tenure_months'] < 6]
    veteran_customers = df[df['tenure_months'] >= 24]
    insights.append({
        'category': 'Customer Lifecycle',
        'insight': f'New customers (<6 months) churn at {new_customers["churned"].mean():.1%} vs {veteran_customers["churned"].mean():.1%} for customers with 2+ years tenure.',
        'severity': 'High',
        'recommendation': 'Implement a 90-day onboarding journey with check-in calls, usage tips, and a loyalty reward at 6 months.'
    })

    # Insight 5: Revenue at risk
    insights.append({
        'category': 'Revenue Risk',
        'insight': f'LKR {kpis["annual_revenue_at_risk"]:,.0f} in annual revenue is at risk from churning customers ({kpis["overall_churn_rate"]}% churn rate).',
        'severity': 'Critical',
        'recommendation': 'Prioritize retention spend on high-value churn-risk segment. Even 5% churn reduction saves LKR {:.0f}k/year.'.format(kpis["annual_revenue_at_risk"] * 0.05 / 1000)
    })

    # Insight 6: Regional network quality
    low_nq_regions = df[df['network_quality_score'] < 7].groupby('region')['churned'].mean()
    if not low_nq_regions.empty:
        worst_region = low_nq_regions.idxmax()
        insights.append({
            'category': 'Network Quality',
            'insight': f'Regions with network quality scores below 7 show elevated churn. {worst_region} has the highest churn among low-quality-network zones.',
            'severity': 'High',
            'recommendation': f'Prioritize network investment in {worst_region} and Jaffna. Share upgrade timeline with customers to improve NPS.'
        })

    return insights


# ──────────────────────────────────────────────────────────────────────────────
# Recommendation Engine
# ──────────────────────────────────────────────────────────────────────────────
def get_recommendations(df):
    recommendations = []

    # Critical churn customers
    critical = df[(df['churn_probability'] > 0.6) & (df['churned'] == 0)].copy()
    critical = critical.nlargest(10, 'final_bill_lkr')[
        ['customer_id', 'subscription_type', 'region', 'final_bill_lkr',
         'churn_probability', 'complaint_count', 'tenure_months']
    ]
    critical['action'] = 'Immediate retention call + discount offer'
    recommendations.append({
        'segment': 'High-Value Churn Risk',
        'count': len(df[(df['churn_probability'] > 0.6) & (df['churned'] == 0)]),
        'top_customers': critical.to_dict('records'),
        'actions': [
            'Personal outreach within 48 hours',
            'Offer 3-month loyalty discount (10-20%)',
            'Priority network support ticket handling',
            'Assign dedicated account manager for Enterprise'
        ]
    })

    # Low usage — upsell opportunity
    low_usage = df[(df['data_usage_gb'] < 5) & (df['churned'] == 0)]
    recommendations.append({
        'segment': 'Low Usage (Disengaged)',
        'count': len(low_usage),
        'actions': [
            'Run "Try More Data" campaign with free 5GB trial',
            'Send personalised usage tips and tutorials',
            'Offer bundle upgrade at discounted rate',
            'Target via SMS/app push notification campaign'
        ]
    })

    # Late payers
    late_payers = df[(df['late_payment'] == 1) & (df['churned'] == 0)]
    recommendations.append({
        'segment': 'Late Payment Risk',
        'count': len(late_payers),
        'actions': [
            'Offer EasyPay auto-debit with 5% discount',
            'Send payment reminders 3 days before due',
            'Provide flexible billing date options',
            'Identify accidental late payers vs. financial distress'
        ]
    })

    return recommendations


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def main():
    print("Running analytics engine...")
    df, monthly = load_data()

    kpis = calculate_kpis(df, monthly)
    segments, df_segmented = segment_analysis(df)
    trend = monthly_trends(monthly)
    risk_summary, df_risk = churn_risk_bands(df_segmented)
    insights = generate_insights(df_risk, kpis, segments)
    recommendations = get_recommendations(df_risk)

    # Save analytics outputs
    os.makedirs('data', exist_ok=True)
    df_risk.to_csv('data/customers_enriched.csv', index=False)
    trend.to_csv('data/monthly_trend.csv', index=False)
    risk_summary.to_csv('data/churn_risk_summary.csv')

    analytics = {
        'kpis': kpis,
        'segments': {k: {str(kk): vv for kk, vv in v.items()} for k, v in segments.items()},
        'insights': insights,
        'recommendations': recommendations,
        'risk_summary': risk_summary.to_dict(),
        'trend': trend.to_dict('records'),
    }

    with open('data/analytics_output.json', 'w') as f:
        json.dump(analytics, f, indent=2, default=str)

    print("KPIs:")
    for k, v in kpis.items():
        print(f"  {k}: {v}")
    print(f"\nInsights generated: {len(insights)}")
    print(f"Recommendations:    {len(recommendations)} segments")
    print("\nAnalytics saved to data/")
    return kpis, df_risk, trend, insights, recommendations

if __name__ == '__main__':
    kpis, df, trend, insights, recs = main()
