"""
Telecom Churn Prediction Model
Logistic Regression + Decision Tree with full evaluation pipeline
"""

import pandas as pd
import numpy as np
import json
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve,
    accuracy_score, f1_score
)
from sklearn.pipeline import Pipeline
import pickle


# ──────────────────────────────────────────────────────────────────────────────
# Feature Engineering
# ──────────────────────────────────────────────────────────────────────────────
def prepare_features(df):
    df = df.copy()

    # Encode categoricals
    le_sub  = LabelEncoder()
    le_reg  = LabelEncoder()
    df['subscription_encoded'] = le_sub.fit_transform(df['subscription_type'])
    df['region_encoded']       = le_reg.fit_transform(df['region'])

    # Derived features
    df['revenue_per_gb']       = df['final_bill_lkr'] / (df['data_usage_gb'] + 0.1)
    df['complaint_per_tenure'] = df['complaint_count'] / (df['tenure_months'] + 1)
    df['ticket_resolution_rate'] = np.where(
        df['support_tickets'] > 0,
        df['tickets_resolved'] / df['support_tickets'], 1.0
    )
    df['payment_stress']       = df['late_payment'] * df['payment_delay_days']
    df['usage_score']          = (
        (df['data_usage_gb'] / df['data_usage_gb'].max()) +
        (df['call_minutes']  / df['call_minutes'].max())
    ) / 2

    feature_cols = [
        'data_usage_gb', 'call_minutes', 'sms_count',
        'roaming_used', 'roaming_charges_lkr',
        'monthly_plan_lkr', 'final_bill_lkr',
        'late_payment', 'payment_delay_days', 'discount_pct',
        'complaint_count', 'support_tickets', 'tickets_resolved',
        'resolution_days', 'network_quality_score', 'nps_score',
        'tenure_months', 'age',
        'subscription_encoded', 'region_encoded',
        'revenue_per_gb', 'complaint_per_tenure',
        'ticket_resolution_rate', 'payment_stress', 'usage_score',
    ]

    X = df[feature_cols]
    y = df['churned']
    return X, y, feature_cols, le_sub, le_reg


# ──────────────────────────────────────────────────────────────────────────────
# Train models
# ──────────────────────────────────────────────────────────────────────────────
def train_models(X_train, X_test, y_train, y_test):
    results = {}

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'),
        'Decision Tree':       DecisionTreeClassifier(max_depth=6, min_samples_split=20, random_state=42, class_weight='balanced'),
        'Random Forest':       RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, class_weight='balanced', n_jobs=-1),
    }

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    best_model = None
    best_auc   = 0

    for name, model in models.items():
        X_tr = X_train_scaled if name == 'Logistic Regression' else X_train
        X_te = X_test_scaled  if name == 'Logistic Regression' else X_test

        model.fit(X_tr, y_train)
        y_pred      = model.predict(X_te)
        y_pred_prob = model.predict_proba(X_te)[:, 1]

        auc = roc_auc_score(y_test, y_pred_prob)
        acc = accuracy_score(y_test, y_pred)
        f1  = f1_score(y_test, y_pred)
        cm  = confusion_matrix(y_test, y_pred)

        # Cross-validation
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(model, X_tr, y_train, cv=cv, scoring='roc_auc')

        results[name] = {
            'model':       model,
            'scaler':      scaler if name == 'Logistic Regression' else None,
            'auc':         round(auc, 4),
            'accuracy':    round(acc, 4),
            'f1_score':    round(f1, 4),
            'cv_auc_mean': round(cv_scores.mean(), 4),
            'cv_auc_std':  round(cv_scores.std(), 4),
            'confusion_matrix': cm.tolist(),
            'classification_report': classification_report(y_test, y_pred, output_dict=True),
        }

        print(f"\n{name}:")
        print(f"  AUC:      {auc:.4f}")
        print(f"  Accuracy: {acc:.4f}")
        print(f"  F1:       {f1:.4f}")
        print(f"  CV AUC:   {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        if auc > best_auc:
            best_auc   = auc
            best_model = name

    print(f"\nBest model: {best_model} (AUC={best_auc:.4f})")
    return results, best_model


# ──────────────────────────────────────────────────────────────────────────────
# Feature importance
# ──────────────────────────────────────────────────────────────────────────────
def get_feature_importance(results, feature_cols):
    importance_data = {}

    # Logistic Regression coefficients
    lr = results['Logistic Regression']['model']
    lr_importance = pd.Series(
        np.abs(lr.coef_[0]),
        index=feature_cols
    ).sort_values(ascending=False)
    importance_data['logistic_regression'] = lr_importance.to_dict()

    # Decision Tree feature importance
    dt = results['Decision Tree']['model']
    dt_importance = pd.Series(
        dt.feature_importances_,
        index=feature_cols
    ).sort_values(ascending=False)
    importance_data['decision_tree'] = dt_importance.to_dict()

    # Random Forest feature importance
    rf = results['Random Forest']['model']
    rf_importance = pd.Series(
        rf.feature_importances_,
        index=feature_cols
    ).sort_values(ascending=False)
    importance_data['random_forest'] = rf_importance.to_dict()

    print("\nTop 10 churn predictors (Random Forest):")
    for feat, imp in list(rf_importance.items())[:10]:
        bar = '█' * int(imp * 200)
        print(f"  {feat:<30} {imp:.4f}  {bar}")

    return importance_data


# ──────────────────────────────────────────────────────────────────────────────
# Predict on full dataset
# ──────────────────────────────────────────────────────────────────────────────
def predict_all_customers(df, results, best_model, feature_cols):
    X, y, _, _, _ = prepare_features(df)

    model = results[best_model]['model']
    scaler = results[best_model].get('scaler')

    X_input = scaler.transform(X) if scaler else X
    proba = model.predict_proba(X_input)[:, 1]

    df_out = df.copy()
    df_out['ml_churn_probability'] = proba.round(4)
    df_out['ml_churn_prediction']  = (proba > 0.5).astype(int)
    df_out['risk_tier'] = pd.cut(
        proba,
        bins=[0, 0.25, 0.50, 0.75, 1.0],
        labels=['Low', 'Medium', 'High', 'Critical']
    )
    return df_out


# ──────────────────────────────────────────────────────────────────────────────
# Save model artefacts
# ──────────────────────────────────────────────────────────────────────────────
def save_artefacts(results, best_model, feature_cols, importance_data):
    os.makedirs('models', exist_ok=True)

    # Save best model
    best = results[best_model]
    with open('models/best_model.pkl', 'wb') as f:
        pickle.dump({'model': best['model'], 'scaler': best.get('scaler'),
                     'feature_cols': feature_cols, 'model_name': best_model}, f)

    # Save metrics summary
    metrics = {
        name: {k: v for k, v in r.items() if k not in ('model', 'scaler')}
        for name, r in results.items()
    }
    with open('models/model_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2, default=str)

    with open('models/feature_importance.json', 'w') as f:
        json.dump(importance_data, f, indent=2, default=str)

    print("\nModel artefacts saved to models/")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def main():
    print("Loading enriched customer data...")
    df = pd.read_csv('data/customers_enriched.csv', parse_dates=['join_date'])
    print(f"  Customers: {len(df)}  |  Churn rate: {df['churned'].mean():.1%}")

    print("\nPreparing features...")
    X, y, feature_cols, _, _ = prepare_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"  Train: {len(X_train)}  |  Test: {len(X_test)}")

    print("\nTraining models...")
    results, best_model = train_models(X_train, X_test, y_train, y_test)

    print("\nComputing feature importance...")
    importance_data = get_feature_importance(results, feature_cols)

    print("\nGenerating predictions for all customers...")
    df_predicted = predict_all_customers(df, results, best_model, feature_cols)
    df_predicted.to_csv('data/customers_with_predictions.csv', index=False)

    save_artefacts(results, best_model, feature_cols, importance_data)

    print("\n✓ ML pipeline complete")
    return results, df_predicted

if __name__ == '__main__':
    results, df_predicted = main()
