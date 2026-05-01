"""
Telecom Customer Analytics Dashboard
Dialog-inspired telecom company KPI & AI Decision dashboard
Run: streamlit run dashboard/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import pickle
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import sys

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Dialog Telecom Analytics",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --dialog-red: #E30613;
        --dialog-dark: #1A1A2E;
        --dialog-mid: #16213E;
        --dialog-accent: #0F3460;
        --dialog-gold: #F5A623;
        --dialog-teal: #00B4D8;
        --dialog-green: #06D6A0;
    }

    .main { background: #F7F8FC; }
    .stApp { font-family: 'DM Sans', sans-serif; }

    .metric-card {
        background: white;
        border-radius: 16px;
        padding: 20px 24px;
        border-left: 4px solid var(--dialog-red);
        box-shadow: 0 2px 12px rgba(0,0,0,0.07);
        margin-bottom: 12px;
    }
    .metric-value {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 2rem;
        font-weight: 700;
        color: #1A1A2E;
        line-height: 1.1;
    }
    .metric-label {
        font-size: 0.78rem;
        color: #6B7280;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 4px;
    }
    .metric-delta {
        font-size: 0.82rem;
        font-weight: 500;
        margin-top: 4px;
    }
    .delta-pos { color: #06D6A0; }
    .delta-neg { color: #E30613; }

    .insight-card {
        background: white;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
        border-left: 4px solid #E30613;
        box-shadow: 0 1px 6px rgba(0,0,0,0.06);
    }
    .insight-critical { border-left-color: #E30613; }
    .insight-high     { border-left-color: #F5A623; }
    .insight-opportunity { border-left-color: #06D6A0; }
    .insight-strategic   { border-left-color: #00B4D8; }

    .severity-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .badge-critical    { background: #FEE2E2; color: #991B1B; }
    .badge-high        { background: #FEF3C7; color: #92400E; }
    .badge-opportunity { background: #D1FAE5; color: #065F46; }
    .badge-strategic   { background: #DBEAFE; color: #1E40AF; }

    .sidebar .stSelectbox label, .sidebar .stSlider label {
        font-size: 0.8rem;
        font-weight: 500;
        color: #374151;
    }

    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif; }

    div[data-testid="stMetric"] {
        background: white;
        padding: 16px 20px;
        border-radius: 12px;
        box-shadow: 0 1px 6px rgba(0,0,0,0.06);
    }
</style>
""", unsafe_allow_html=True)

# ── Helpers ────────────────────────────────────────────────────────────────────
COLORS = {
    'red':   '#E30613', 'gold':  '#F5A623', 'teal':  '#00B4D8',
    'green': '#06D6A0', 'navy':  '#1A1A2E', 'mid':   '#16213E',
    'purple':'#7C3AED', 'coral': '#F97316',
}
PLOTLY_TEMPLATE = dict(
    paper_bgcolor='white', plot_bgcolor='white',
    font=dict(family='DM Sans, sans-serif', color='#374151'),
    colorway=[COLORS['red'], COLORS['teal'], COLORS['gold'],
              COLORS['green'], COLORS['purple'], COLORS['coral']],
)

@st.cache_data
def load_data():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    df       = pd.read_csv(f'{base}/data/customers_with_predictions.csv')
    trend_df = pd.read_csv(f'{base}/data/monthly_trend.csv')

    with open(f'{base}/data/analytics_output.json') as f:
        analytics = json.load(f)

    with open(f'{base}/models/feature_importance.json') as f:
        fi = json.load(f)

    with open(f'{base}/models/model_metrics.json') as f:
        metrics = json.load(f)

    return df, trend_df, analytics, fi, metrics

df, trend_df, analytics, fi, model_metrics = load_data()
kpis = analytics['kpis']
insights = analytics['insights']
recs = analytics['recommendations']

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📡 Dialog Analytics")
    st.markdown("---")

    page = st.radio(
        "Navigation",
        ["📊 Executive Dashboard", "👥 Customer Segments",
         "🤖 Churn Prediction", "💡 Insights & Actions", "🔍 Customer Lookup"]
    )

    st.markdown("---")
    st.markdown("**Filters**")

    sub_filter = st.multiselect(
        "Subscription Type",
        options=['Prepaid', 'Postpaid', 'Broadband', 'Enterprise'],
        default=['Prepaid', 'Postpaid', 'Broadband', 'Enterprise']
    )
    region_filter = st.multiselect(
        "Region",
        options=sorted(df['region'].unique()),
        default=sorted(df['region'].unique())
    )

    df_filtered = df[
        df['subscription_type'].isin(sub_filter) &
        df['region'].isin(region_filter)
    ]

    st.markdown(f"**Showing:** {len(df_filtered):,} customers")
    st.markdown("---")
    st.caption("Data period: Jan–Jun 2024")
    st.caption("Model: Logistic Regression")

# ── Page helpers ───────────────────────────────────────────────────────────────
def metric_card(value, label, delta=None, delta_type='pos', prefix='', suffix=''):
    delta_html = ''
    if delta:
        cls = 'delta-pos' if delta_type == 'pos' else 'delta-neg'
        delta_html = f'<div class="metric-delta {cls}">{delta}</div>'
    return f"""
    <div class="metric-card">
        <div class="metric-value">{prefix}{value}{suffix}</div>
        <div class="metric-label">{label}</div>
        {delta_html}
    </div>
    """

def severity_badge(sev):
    mapping = {
        'Critical': ('critical', '🔴 Critical'),
        'High': ('high', '🟠 High'),
        'Opportunity': ('opportunity', '🟢 Opportunity'),
        'Strategic': ('strategic', '🔵 Strategic'),
    }
    cls, label = mapping.get(sev, ('high', sev))
    return f'<span class="severity-badge badge-{cls}">{label}</span>'


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — EXECUTIVE DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
if page == "📊 Executive Dashboard":
    st.markdown("# 📊 Executive Dashboard")
    st.markdown("**Dialog Telecom · Customer Analytics Platform · Q1-Q2 2024**")
    st.markdown("---")

    # ── KPI Row ──────────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(metric_card(f"{kpis['active_customers']:,}", "Active Customers",
                                delta="↑ +3.2% vs last month", delta_type='pos'),
                    unsafe_allow_html=True)
    with c2:
        rev_m = kpis['monthly_revenue_lkr'] / 1_000_000
        st.markdown(metric_card(f"LKR {rev_m:.1f}M", "Monthly Revenue",
                                delta="↑ +5.1% MoM", delta_type='pos'),
                    unsafe_allow_html=True)
    with c3:
        st.markdown(metric_card(f"{kpis['overall_churn_rate']}%", "Churn Rate",
                                delta="↑ +1.2% vs target", delta_type='neg'),
                    unsafe_allow_html=True)
    with c4:
        clv = kpis['avg_clv_lkr'] / 1000
        st.markdown(metric_card(f"LKR {clv:.0f}k", "Avg Customer LTV",
                                delta="↑ +7.4% YoY", delta_type='pos'),
                    unsafe_allow_html=True)

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        st.markdown(metric_card(f"{kpis['avg_revenue_per_user']:,.0f}", "ARPU (LKR/month)",
                                prefix='LKR '), unsafe_allow_html=True)
    with c6:
        st.markdown(metric_card(f"{kpis['avg_data_usage_gb']} GB", "Avg Data Usage/Month"),
                    unsafe_allow_html=True)
    with c7:
        st.markdown(metric_card(f"{kpis['net_promoter_score']}", "Net Promoter Score"),
                    unsafe_allow_html=True)
    with c8:
        at_risk_m = kpis['annual_revenue_at_risk'] / 1_000_000
        st.markdown(metric_card(f"LKR {at_risk_m:.1f}M", "Annual Revenue at Risk",
                                delta="From churning customers", delta_type='neg'),
                    unsafe_allow_html=True)

    st.markdown("---")

    # ── Revenue Trend ─────────────────────────────────────────────────────────
    col_left, col_right = st.columns([3, 2])
    with col_left:
        st.markdown("#### Monthly Revenue Trend")
        fig_rev = go.Figure()
        fig_rev.add_trace(go.Bar(
            x=trend_df['month_label'],
            y=trend_df['total_revenue'] / 1_000_000,
            marker_color=COLORS['red'],
            name='Revenue (LKR M)',
            opacity=0.85
        ))
        fig_rev.add_trace(go.Scatter(
            x=trend_df['month_label'],
            y=trend_df['avg_arpu'],
            mode='lines+markers',
            line=dict(color=COLORS['teal'], width=2.5),
            marker=dict(size=7),
            name='ARPU (LKR)',
            yaxis='y2'
        ))
        fig_rev.update_layout(
            **PLOTLY_TEMPLATE,
            height=300,
            legend=dict(orientation='h', y=1.1),
            yaxis=dict(title='Revenue (LKR M)'),
            yaxis2=dict(title='ARPU (LKR)', overlaying='y', side='right'),
            margin=dict(l=40, r=40, t=30, b=30),
        )
        st.plotly_chart(fig_rev, use_container_width=True)

    with col_right:
        st.markdown("#### Customer Mix")
        sub_counts = df_filtered['subscription_type'].value_counts()
        fig_pie = go.Figure(go.Pie(
            labels=sub_counts.index,
            values=sub_counts.values,
            hole=0.55,
            marker_colors=[COLORS['red'], COLORS['teal'],
                           COLORS['gold'], COLORS['green']],
            textinfo='label+percent',
            textfont_size=12,
        ))
        fig_pie.update_layout(
            **PLOTLY_TEMPLATE, height=300,
            margin=dict(l=20, r=20, t=10, b=10),
            showlegend=False,
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    # ── Churn by Subscription + Region ───────────────────────────────────────
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Churn Rate by Subscription")
        churn_sub = df_filtered.groupby('subscription_type')['churned'].mean().reset_index()
        churn_sub.columns = ['type', 'churn_rate']
        churn_sub['churn_pct'] = (churn_sub['churn_rate'] * 100).round(1)
        churn_sub = churn_sub.sort_values('churn_pct', ascending=True)
        fig_churn = go.Figure(go.Bar(
            x=churn_sub['churn_pct'], y=churn_sub['type'],
            orientation='h',
            marker_color=[COLORS['green'] if v < 20 else COLORS['gold'] if v < 25 else COLORS['red']
                          for v in churn_sub['churn_pct']],
            text=[f"{v}%" for v in churn_sub['churn_pct']],
            textposition='outside',
        ))
        fig_churn.update_layout(
            **PLOTLY_TEMPLATE, height=260,
            xaxis=dict(title='Churn Rate (%)'),
            margin=dict(l=10, r=60, t=10, b=30),
        )
        st.plotly_chart(fig_churn, use_container_width=True)

    with col_b:
        st.markdown("#### Revenue by Region")
        rev_region = df_filtered.groupby('region')['final_bill_lkr'].sum().reset_index()
        rev_region = rev_region.sort_values('final_bill_lkr', ascending=False)
        fig_reg = go.Figure(go.Bar(
            x=rev_region['region'],
            y=rev_region['final_bill_lkr'] / 1000,
            marker_color=COLORS['teal'],
            opacity=0.85,
        ))
        fig_reg.update_layout(
            **PLOTLY_TEMPLATE, height=260,
            yaxis=dict(title='Revenue (LKR \'000)'),
            margin=dict(l=40, r=20, t=10, b=30),
        )
        st.plotly_chart(fig_reg, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — CUSTOMER SEGMENTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "👥 Customer Segments":
    st.markdown("# 👥 Customer Segments")
    st.markdown("---")

    # Segment summary table
    seg_df = df_filtered.groupby('subscription_type').agg(
        Customers=('customer_id', 'count'),
        Churn_Rate=('churned', lambda x: f"{x.mean()*100:.1f}%"),
        Avg_Revenue=('final_bill_lkr', lambda x: f"LKR {x.mean():,.0f}"),
        Avg_Data_GB=('data_usage_gb', lambda x: f"{x.mean():.1f}"),
        Avg_Tenure=('tenure_months', lambda x: f"{x.mean():.0f} mo"),
        Avg_Complaints=('complaint_count', lambda x: f"{x.mean():.2f}"),
        Avg_NPS=('nps_score', lambda x: f"{x.mean():.1f}"),
    ).reset_index()
    seg_df.columns = ['Subscription', 'Customers', 'Churn Rate', 'Avg Revenue',
                       'Avg Data (GB)', 'Avg Tenure', 'Avg Complaints', 'Avg NPS']
    st.markdown("#### Subscription Segment Summary")
    st.dataframe(seg_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Data Usage Distribution")
        fig_hist = go.Figure()
        for sub in df_filtered['subscription_type'].unique():
            sub_data = df_filtered[df_filtered['subscription_type'] == sub]['data_usage_gb']
            fig_hist.add_trace(go.Histogram(
                x=sub_data, name=sub, opacity=0.65, nbinsx=30
            ))
        fig_hist.update_layout(**PLOTLY_TEMPLATE, height=320, barmode='overlay',
                               xaxis_title='Data Usage (GB)',
                               margin=dict(l=40, r=20, t=10, b=40))
        st.plotly_chart(fig_hist, use_container_width=True)

    with col2:
        st.markdown("#### Revenue vs Data Usage (by Churn Risk)")
        sample = df_filtered.sample(min(500, len(df_filtered)), random_state=42)
        fig_scatter = px.scatter(
            sample,
            x='data_usage_gb', y='final_bill_lkr',
            color='risk_tier',
            color_discrete_map={
                'Low': COLORS['green'], 'Medium': COLORS['gold'],
                'High': COLORS['coral'], 'Critical': COLORS['red'],
            },
            size='complaint_count',
            size_max=12,
            hover_data=['customer_id', 'subscription_type', 'region'],
            labels={'data_usage_gb': 'Data Usage (GB)', 'final_bill_lkr': 'Monthly Bill (LKR)'},
        )
        fig_scatter.update_layout(**PLOTLY_TEMPLATE, height=320,
                                   margin=dict(l=40, r=20, t=10, b=40))
        st.plotly_chart(fig_scatter, use_container_width=True)

    # Tenure cohorts
    st.markdown("#### Churn Rate by Tenure Cohort")
    df_filtered['tenure_cohort'] = pd.cut(
        df_filtered['tenure_months'],
        bins=[0, 6, 12, 24, 36, 60],
        labels=['0-6 mo', '6-12 mo', '12-24 mo', '24-36 mo', '36-60 mo']
    )
    tenure_churn = df_filtered.groupby('tenure_cohort', observed=True).agg(
        churn_rate=('churned', 'mean'),
        count=('customer_id', 'count')
    ).reset_index()
    fig_tenure = go.Figure()
    fig_tenure.add_trace(go.Bar(
        x=tenure_churn['tenure_cohort'].astype(str),
        y=(tenure_churn['churn_rate'] * 100).round(1),
        marker_color=[COLORS['red'], COLORS['coral'], COLORS['gold'],
                      COLORS['teal'], COLORS['green']],
        text=[f"{v:.1f}%" for v in tenure_churn['churn_rate'] * 100],
        textposition='outside',
    ))
    fig_tenure.update_layout(**PLOTLY_TEMPLATE, height=280,
                              yaxis_title='Churn Rate (%)',
                              margin=dict(l=40, r=20, t=10, b=40))
    st.plotly_chart(fig_tenure, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — CHURN PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Churn Prediction":
    st.markdown("# 🤖 AI Churn Prediction Engine")
    st.markdown("---")

    # Model performance
    st.markdown("#### Model Performance Comparison")
    perf_data = []
    for name, m in model_metrics.items():
        perf_data.append({
            'Model': name,
            'AUC-ROC': m['auc'],
            'Accuracy': m['accuracy'],
            'F1 Score': m['f1_score'],
            'CV AUC (mean)': m['cv_auc_mean'],
            'CV AUC (std)': f"±{m['cv_auc_std']}",
        })
    perf_df = pd.DataFrame(perf_data)
    st.dataframe(perf_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("#### Feature Importance (Random Forest)")
        rf_fi = fi['random_forest']
        fi_df = pd.DataFrame(list(rf_fi.items()), columns=['Feature', 'Importance'])
        fi_df = fi_df.nlargest(15, 'Importance').sort_values('Importance')

        # Clean up feature names
        fi_df['Feature'] = fi_df['Feature'].str.replace('_', ' ').str.title()

        fig_fi = go.Figure(go.Bar(
            x=fi_df['Importance'],
            y=fi_df['Feature'],
            orientation='h',
            marker_color=COLORS['red'],
            opacity=0.85,
        ))
        fig_fi.update_layout(**PLOTLY_TEMPLATE, height=400,
                              xaxis_title='Feature Importance',
                              margin=dict(l=10, r=30, t=10, b=30))
        st.plotly_chart(fig_fi, use_container_width=True)

    with col2:
        st.markdown("#### Risk Distribution")
        risk_counts = df_filtered['risk_tier'].value_counts()
        ordered_tiers = ['Low', 'Medium', 'High', 'Critical']
        risk_counts = risk_counts.reindex([t for t in ordered_tiers if t in risk_counts.index])
        fig_risk = go.Figure(go.Pie(
            labels=risk_counts.index,
            values=risk_counts.values,
            hole=0.5,
            marker_colors=[COLORS['green'], COLORS['gold'],
                           COLORS['coral'], COLORS['red']],
            textinfo='label+percent',
        ))
        fig_risk.update_layout(**PLOTLY_TEMPLATE, height=300,
                               margin=dict(l=10, r=10, t=10, b=10),
                               showlegend=False)
        st.plotly_chart(fig_risk, use_container_width=True)

        # Risk tier KPIs
        for tier in ordered_tiers:
            tier_df = df_filtered[df_filtered['risk_tier'] == tier]
            if len(tier_df) > 0:
                color = {'Low': '🟢', 'Medium': '🟡', 'High': '🟠', 'Critical': '🔴'}[tier]
                st.metric(
                    f"{color} {tier}",
                    f"{len(tier_df):,} customers",
                    f"LKR {tier_df['final_bill_lkr'].sum():,.0f}/mo"
                )

    # High risk customers table
    st.markdown("---")
    st.markdown("#### 🚨 Critical Churn Risk Customers (Top 20)")
    critical_df = df_filtered[df_filtered['risk_tier'].isin(['Critical', 'High'])].nlargest(20, 'final_bill_lkr')[[
        'customer_id', 'subscription_type', 'region', 'tenure_months',
        'final_bill_lkr', 'ml_churn_probability', 'complaint_count',
        'data_usage_gb', 'nps_score', 'risk_tier'
    ]].copy()
    critical_df.columns = ['Customer ID', 'Plan', 'Region', 'Tenure (mo)',
                            'Monthly Bill (LKR)', 'Churn Prob', 'Complaints',
                            'Data (GB)', 'NPS', 'Risk Tier']
    critical_df['Churn Prob'] = (critical_df['Churn Prob'] * 100).round(1).astype(str) + '%'
    critical_df['Monthly Bill (LKR)'] = critical_df['Monthly Bill (LKR)'].apply(lambda x: f"{x:,.0f}")
    st.dataframe(critical_df, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — INSIGHTS & ACTIONS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "💡 Insights & Actions":
    st.markdown("# 💡 Business Insights & Recommendations")
    st.markdown("---")

    st.markdown("#### AI-Generated Business Insights")
    for ins in insights:
        sev = ins['severity']
        border_class = {
            'Critical': 'insight-critical', 'High': 'insight-high',
            'Opportunity': 'insight-opportunity', 'Strategic': 'insight-strategic'
        }.get(sev, 'insight-high')
        st.markdown(f"""
        <div class="insight-card {border_class}">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                <strong style="font-size:0.85rem; color:#6B7280; text-transform:uppercase; letter-spacing:0.05em;">
                    {ins['category']}
                </strong>
                {severity_badge(sev)}
            </div>
            <p style="margin:0 0 8px; font-size:0.95rem; color:#1F2937; line-height:1.5;">
                📊 {ins['insight']}
            </p>
            <p style="margin:0; font-size:0.88rem; color:#4B5563; background:#F9FAFB;
                      padding:8px 12px; border-radius:8px; line-height:1.4;">
                💡 <strong>Action:</strong> {ins['recommendation']}
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 🎯 Targeted Action Plans")
    for rec in recs:
        with st.expander(f"**{rec['segment']}** — {rec['count']:,} customers"):
            st.markdown("**Recommended Actions:**")
            for i, action in enumerate(rec['actions'], 1):
                st.markdown(f"  {i}. {action}")

            if 'top_customers' in rec and rec['top_customers']:
                st.markdown("**Priority Customers (by revenue):**")
                top_df = pd.DataFrame(rec['top_customers'])
                if 'final_bill_lkr' in top_df.columns:
                    top_df['final_bill_lkr'] = top_df['final_bill_lkr'].apply(lambda x: f"LKR {x:,.0f}")
                st.dataframe(top_df[['customer_id', 'subscription_type', 'region',
                                      'final_bill_lkr', 'churn_probability']],
                             hide_index=True, use_container_width=True)

    st.markdown("---")
    st.markdown("#### 📊 Complaint Impact on Churn")
    df_filtered['complaint_segment'] = pd.cut(
        df_filtered['complaint_count'],
        bins=[-1, 0, 1, 2, 10],
        labels=['0 complaints', '1 complaint', '2 complaints', '3+ complaints']
    )
    comp_churn = df_filtered.groupby('complaint_segment', observed=True)['churned'].mean().reset_index()
    comp_churn['churn_pct'] = (comp_churn['churned'] * 100).round(1)

    fig_comp = go.Figure(go.Bar(
        x=comp_churn['complaint_segment'].astype(str),
        y=comp_churn['churn_pct'],
        marker_color=[COLORS['green'], COLORS['gold'], COLORS['coral'], COLORS['red']],
        text=[f"{v}%" for v in comp_churn['churn_pct']],
        textposition='outside',
    ))
    fig_comp.update_layout(**PLOTLY_TEMPLATE, height=300,
                           yaxis_title='Churn Rate (%)',
                           margin=dict(l=40, r=20, t=10, b=40))
    st.plotly_chart(fig_comp, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — CUSTOMER LOOKUP
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Customer Lookup":
    st.markdown("# 🔍 Customer 360° View")
    st.markdown("---")

    cust_id = st.selectbox(
        "Search Customer ID",
        options=df_filtered['customer_id'].tolist(),
        index=0
    )

    cust = df_filtered[df_filtered['customer_id'] == cust_id].iloc[0]

    risk_colors = {'Low': COLORS['green'], 'Medium': COLORS['gold'],
                   'High': COLORS['coral'], 'Critical': COLORS['red']}
    risk_color  = risk_colors.get(str(cust.get('risk_tier', 'Low')), COLORS['gold'])

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="metric-card" style="border-left-color:{risk_color}">
            <div class="metric-value">{cust['customer_id']}</div>
            <div class="metric-label">Customer ID</div>
            <div class="metric-delta" style="color:{risk_color}">
                ⚠ Risk: {cust.get('risk_tier', 'N/A')} | Churn Prob: {cust['ml_churn_probability']*100:.1f}%
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(metric_card(
            f"LKR {cust['final_bill_lkr']:,.0f}",
            "Monthly Bill",
            delta=f"Tenure: {cust['tenure_months']} months"
        ), unsafe_allow_html=True)

    with col3:
        st.markdown(metric_card(
            f"{cust['subscription_type']}",
            f"Region: {cust['region']}",
            delta=f"NPS: {cust['nps_score']} | Age: {cust['age']}"
        ), unsafe_allow_html=True)

    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Usage Profile")
        fig_gauge = go.Figure()
        metrics_vals = [
            ('Data Usage', cust['data_usage_gb'], df['data_usage_gb'].max(), 'GB'),
            ('Call Minutes', cust['call_minutes'], df['call_minutes'].max(), 'min'),
            ('NPS Score', cust['nps_score'], 10, '/10'),
        ]
        for i, (label, val, max_val, unit) in enumerate(metrics_vals):
            fig_gauge.add_trace(go.Indicator(
                mode='gauge+number',
                value=val,
                title={'text': label},
                gauge=dict(
                    axis=dict(range=[0, max_val]),
                    bar=dict(color=COLORS['red']),
                    bgcolor='#F3F4F6',
                ),
                domain={'row': 0, 'column': i},
                number={'suffix': f' {unit}'},
            ))
        fig_gauge.update_layout(
            **PLOTLY_TEMPLATE,
            grid=dict(rows=1, columns=3),
            height=220,
            margin=dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    with col_b:
        st.markdown("#### Customer Details")
        details = {
            'Subscription Type': cust['subscription_type'],
            'Region': cust['region'],
            'Tenure': f"{cust['tenure_months']} months",
            'Data Usage': f"{cust['data_usage_gb']:.1f} GB/month",
            'Call Minutes': f"{cust['call_minutes']:.0f} min/month",
            'Monthly Bill': f"LKR {cust['final_bill_lkr']:,.0f}",
            'Complaints': int(cust['complaint_count']),
            'Support Tickets': int(cust['support_tickets']),
            'Late Payments': 'Yes' if cust['late_payment'] else 'No',
            'Network Quality': f"{cust['network_quality_score']:.1f}/10",
            'NPS Score': f"{cust['nps_score']:.1f}/10",
            'Churn Probability': f"{cust['ml_churn_probability']*100:.1f}%",
            'Risk Tier': cust.get('risk_tier', 'N/A'),
        }
        for k, v in details.items():
            col_k, col_v = st.columns([1, 1])
            col_k.markdown(f"<span style='color:#6B7280; font-size:0.85rem;'>{k}</span>",
                          unsafe_allow_html=True)
            col_v.markdown(f"<strong>{v}</strong>", unsafe_allow_html=True)
