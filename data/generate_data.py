"""
Telecom Customer Data Generator
Simulates Dialog-like telecom company customer data
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

np.random.seed(42)
random.seed(42)

N_CUSTOMERS = 2000
START_DATE = datetime(2024, 1, 1)

# ── Customer profiles ──────────────────────────────────────────────────────────
subscription_types = ['Prepaid', 'Postpaid', 'Broadband', 'Enterprise']
sub_weights        = [0.45, 0.30, 0.15, 0.10]

regions = ['Colombo', 'Kandy', 'Galle', 'Jaffna', 'Negombo',
           'Anuradhapura', 'Kurunegala', 'Ratnapura']

def generate_customers():
    customer_ids = [f"DLG{str(i).zfill(6)}" for i in range(1, N_CUSTOMERS + 1)]
    subs = np.random.choice(subscription_types, N_CUSTOMERS, p=sub_weights)

    # Age correlates with subscription type
    ages = []
    for s in subs:
        if s == 'Prepaid':
            ages.append(int(np.random.normal(28, 8)))
        elif s == 'Postpaid':
            ages.append(int(np.random.normal(38, 10)))
        elif s == 'Broadband':
            ages.append(int(np.random.normal(35, 12)))
        else:
            ages.append(int(np.random.normal(42, 8)))
    ages = np.clip(ages, 18, 70)

    tenure_months = np.random.choice(range(1, 61), N_CUSTOMERS,
                                     p=np.exp(-0.03 * np.arange(60)) /
                                       np.sum(np.exp(-0.03 * np.arange(60))))

    regions_list = np.random.choice(regions, N_CUSTOMERS,
                                    p=[0.30,0.15,0.12,0.08,0.10,0.08,0.09,0.08])

    join_dates = [START_DATE - timedelta(days=int(t * 30))
                  for t in tenure_months]

    return pd.DataFrame({
        'customer_id': customer_ids,
        'subscription_type': subs,
        'age': ages,
        'region': regions_list,
        'tenure_months': tenure_months,
        'join_date': join_dates,
    })

def generate_usage(customers):
    n = len(customers)
    subs = customers['subscription_type'].values

    # Data usage (GB/month) — Postpaid & Broadband use more
    data_multiplier = {'Prepaid': 1.0, 'Postpaid': 2.5,
                       'Broadband': 5.0, 'Enterprise': 8.0}
    data_usage = np.array([
        max(0, np.random.normal(data_multiplier[s] * 10, data_multiplier[s] * 3))
        for s in subs
    ])

    # Call minutes
    call_multiplier = {'Prepaid': 1.0, 'Postpaid': 2.0,
                       'Broadband': 0.3, 'Enterprise': 3.0}
    call_minutes = np.array([
        max(0, np.random.normal(call_multiplier[s] * 200, call_multiplier[s] * 80))
        for s in subs
    ])

    # SMS count
    sms_count = np.maximum(0, np.random.normal(50, 30, n)).astype(int)

    # Roaming usage (1 = yes)
    roaming = np.random.choice([0, 1], n, p=[0.80, 0.20])
    roaming_charges = roaming * np.random.uniform(200, 2000, n)

    return pd.DataFrame({
        'customer_id': customers['customer_id'],
        'data_usage_gb': data_usage.round(2),
        'call_minutes': call_minutes.round(1),
        'sms_count': sms_count,
        'roaming_used': roaming,
        'roaming_charges_lkr': roaming_charges.round(2),
    })

def generate_billing(customers, usage):
    subs = customers['subscription_type'].values

    base_plan = {'Prepaid': 500,  'Postpaid': 1500,
                 'Broadband': 2500, 'Enterprise': 8000}

    monthly_charges = np.array([
        base_plan[s] + np.random.uniform(-100, 200)
        for s in subs
    ])

    # Recharge amount for prepaid, bill amount for others
    recharge_amounts = monthly_charges + usage['roaming_charges_lkr'].values * 0.5
    recharge_amounts = np.maximum(recharge_amounts, 200)

    # Payment behaviour
    late_payment = np.random.choice([0, 1], len(customers), p=[0.82, 0.18])
    payment_delay_days = late_payment * np.random.randint(5, 45, len(customers))

    # Discounts / promotions
    has_promotion = np.random.choice([0, 1], len(customers), p=[0.65, 0.35])
    discount_pct  = has_promotion * np.random.choice([5, 10, 15, 20], len(customers))

    final_bill = recharge_amounts * (1 - discount_pct / 100)

    return pd.DataFrame({
        'customer_id': customers['customer_id'],
        'monthly_plan_lkr': monthly_charges.round(2),
        'recharge_amount_lkr': recharge_amounts.round(2),
        'final_bill_lkr': final_bill.round(2),
        'late_payment': late_payment,
        'payment_delay_days': payment_delay_days,
        'has_promotion': has_promotion,
        'discount_pct': discount_pct,
    })

def generate_service(customers):
    n = len(customers)
    # Complaints — higher for short tenure and certain regions
    base_complaint_rate = 0.25
    complaint_count = np.random.poisson(base_complaint_rate * 3, n)

    # Network quality score (1-10) varies by region
    region_quality = {
        'Colombo': 8.5, 'Kandy': 7.8, 'Galle': 7.5, 'Jaffna': 6.5,
        'Negombo': 8.0, 'Anuradhapura': 6.8, 'Kurunegala': 7.2, 'Ratnapura': 6.9
    }
    network_score = np.array([
        max(1, min(10, region_quality[r] + np.random.normal(0, 0.8)))
        for r in customers['region']
    ])

    # Support tickets
    support_tickets = np.maximum(0, np.random.poisson(0.8, n))
    # Tickets resolved
    resolved = (support_tickets > 0) & (np.random.random(n) > 0.15)
    resolution_days = np.where(support_tickets > 0,
                                np.random.randint(1, 14, n), 0)

    # NPS score (0-10)
    nps = np.clip(
        network_score + np.random.normal(0, 1.5, n) - complaint_count * 0.5,
        0, 10
    ).round(1)

    return pd.DataFrame({
        'customer_id': customers['customer_id'],
        'complaint_count': complaint_count,
        'support_tickets': support_tickets,
        'tickets_resolved': resolved.astype(int),
        'resolution_days': resolution_days,
        'network_quality_score': network_score.round(1),
        'nps_score': nps,
    })

def generate_churn(customers, usage, billing, service):
    """
    Churn probability based on realistic factors
    """
    n = len(customers)

    # Base churn rate ~18%
    churn_prob = np.full(n, 0.18)

    # Complaints increase churn
    churn_prob += service['complaint_count'].values * 0.08

    # Low data usage = disengaged
    low_usage = usage['data_usage_gb'].values < 5
    churn_prob += low_usage * 0.10

    # Late payment suggests dissatisfaction
    churn_prob += billing['late_payment'].values * 0.06

    # Short tenure = higher churn
    short_tenure = customers['tenure_months'].values < 6
    churn_prob += short_tenure * 0.12

    # Promotions reduce churn
    churn_prob -= billing['has_promotion'].values * 0.05

    # Low NPS increases churn
    low_nps = service['nps_score'].values < 5
    churn_prob += low_nps * 0.10

    # Postpaid churns less
    postpaid = customers['subscription_type'].values == 'Postpaid'
    churn_prob -= postpaid * 0.06

    # Enterprise churns least
    enterprise = customers['subscription_type'].values == 'Enterprise'
    churn_prob -= enterprise * 0.12

    churn_prob = np.clip(churn_prob, 0.02, 0.85)
    churned = (np.random.random(n) < churn_prob).astype(int)

    return pd.DataFrame({
        'customer_id': customers['customer_id'],
        'churned': churned,
        'churn_probability': churn_prob.round(3),
    })

def main():
    print("Generating telecom customer dataset...")
    customers = generate_customers()
    usage     = generate_usage(customers)
    billing   = generate_billing(customers, usage)
    service   = generate_service(customers)
    churn     = generate_churn(customers, usage, billing, service)

    # Merge all into master dataset
    df = customers.copy()
    for frame in [usage, billing, service, churn]:
        df = df.merge(frame, on='customer_id')

    # Monthly snapshots (6 months)
    monthly_records = []
    for month_offset in range(6):
        snapshot = df.copy()
        snapshot['month'] = (START_DATE + timedelta(days=month_offset * 30)).strftime('%Y-%m')
        # Add slight variation per month
        snapshot['data_usage_gb']    *= np.random.uniform(0.85, 1.15, len(df))
        snapshot['call_minutes']     *= np.random.uniform(0.90, 1.10, len(df))
        snapshot['final_bill_lkr']   *= np.random.uniform(0.95, 1.08, len(df))
        monthly_records.append(snapshot)

    monthly_df = pd.concat(monthly_records, ignore_index=True)

    # Save
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/customers_master.csv', index=False)
    monthly_df.to_csv('data/monthly_snapshots.csv', index=False)

    print(f"  Master dataset:     {len(df)} customers")
    print(f"  Monthly snapshots:  {len(monthly_df)} records")
    print(f"  Churn rate:         {df['churned'].mean():.1%}")
    print(f"  Avg monthly bill:   LKR {df['final_bill_lkr'].mean():,.0f}")
    print("Done. Files saved to data/")
    return df

if __name__ == '__main__':
    df = main()
    print("\nSample data:")
    print(df.head(3).to_string())
