---
name: dat-feature-engineering-tabular-ml
description: >-
  Use when: Preparing features from transactional, event, or demographic tables for XGBoost, LightGBM, CatBoost, or linear models. Designs and validates predictive features for tabular ML models (churn, credit risk, propensity, demand) while strictly enforcing temporal cutoffs and pipeline-based preprocessing to prevent data leakage. Produces: Point-in-time feature dictionary with cutoff rules and production availability. | Kích hoạt khi cần: Kỹ thuật đặc trưng chống rò rỉ dữ liệu cho Machine Learning dạng bảng - Thiết kế và kiểm chứng đặc trưng dự báo cho mô hình ML dạng bảng (churn, rủi ro tín dụng, nhu cầu) với quy tắc cắt mốc thời gian nghiêm ngặt và pipeline tiền xử lý chống rò rỉ dữ liệu..
---

# Leakage-Safe Feature Engineering for Tabular Machine Learning (Kỹ thuật đặc trưng chống rò rỉ dữ liệu cho Machine Learning dạng bảng)

> **Language Rule / Quy tắc ngôn ngữ:** Respond in the user's language (English or Vietnamese) or bilingually when requested.
> **Category / Danh mục:** Data Analytics & Spreadsheets | **Repository:** `vbc-official/dat-feature-engineering-tabular-ml`
> **VI Summary:** Thiết kế và kiểm chứng đặc trưng dự báo cho mô hình ML dạng bảng (churn, rủi ro tín dụng, nhu cầu) với quy tắc cắt mốc thời gian nghiêm ngặt và pipeline tiền xử lý chống rò rỉ dữ liệu.

## 1. When to Use / Khi nào kích hoạt
- Preparing features from transactional, event, or demographic tables for XGBoost, LightGBM, CatBoost, or linear models.
- Auditing a high-accuracy prototype model that suspiciously drops in production due to target leakage.
- Building reproducible Scikit-Learn or Polars feature pipelines with proper train/validation/test isolation.

## 2. Core Principles & Standards / Nguyên tắc & Tiêu chuẩn
- Point-in-time correctness is mandatory: every feature for prediction time T must use strictly data observed at or before T.
- Fit all stateful transformers (imputers, scalers, target encoders, PCA) exclusively on the training fold inside a Pipeline.
- Verify feature availability at inference time in production before including it in training.

## 3. Required Inputs / Dữ liệu đầu vào
| Input Field | Requirement & Format |
| :--- | :--- |
| **Target & Prediction Timing** | What is being predicted, exact label window, and the decision timestamp T. |
| **Source Tables** | Entity attributes and timestamped event/transaction logs. |
| **Model Family** | Tree-based (LightGBM/XGBoost) vs linear/neural (determines scaling and encoding needs). |
| **Split Strategy** | Time-based split, group-based split (by customer_id), or stratified split. |

## 4. Step-by-Step Workflow / Quy trình thực hiện
### Step 1: Lock Prediction Cutoff and Split Strategy
  - Define the exact prediction timestamp T and label horizon (e.g., features <= T, churn label in (T, T+30d]).
  - Choose a leak-free split (out-of-time validation for temporal tasks; GroupKFold if one entity has multiple rows).

### Step 2: Engineer Point-in-Time Behavioral Features
  - Compute rolling window aggregations (7d, 30d, 90d counts, sums, means, trends/ratios) strictly filtered to event_ts <= T.
  - Create domain ratios (e.g., recent_30d_spend / avg_90d_spend, days_since_last_login) and missingness indicator flags.

### Step 3: Audit for Target and Temporal Leakage
  - Check every feature against a leakage checklist: 'Could this column only exist after the outcome occurred?' (e.g., cancellation_reason, refund_date).
  - Inspect top feature importances on a quick baseline; any single feature giving >0.98 AUC is almost always leakage.

### Step 4: Configure Fold-Safe Encoding and Scaling
  - Wrap numeric imputation/scaling and categorical encoding (One-Hot, Ordinal, or out-of-fold Target Encoding) inside sklearn ColumnTransformer/Pipeline.
  - Handle unseen categories in test/production gracefully (handle_unknown='ignore' or explicit rare-bucket).

### Step 5: Document Feature Contract and Production Parity
  - Record exact SQL/Python definitions, null defaults, and latency constraints for each feature.
  - Run a training-serving skew check comparing feature distributions between offline train and live scoring.

## 5. Rules, Formulas & Guardrails / Quy tắc kiểm soát
- Temporal Guard: feature_event_timestamp <= prediction_cutoff_timestamp < label_window_end.
- Ratio Trend Feature = (value_last_30d + eps) / (value_prev_60d / 2 + eps) to capture momentum without division by zero.
- Pipeline Rule: NEVER call fit_transform() on the full dataset before train_test_split().

## 6. Common Pitfalls & Verification Checklist / Lỗi thường gặp & Checklist nghiệm thu
### Common Pitfalls to Avoid
- [!] Using a customer's current 'account_status' or 'total_lifetime_orders' computed today to predict churn 6 months ago.
- [!] Applying StandardScaler or TargetEncoder before splitting into train/test, leaking validation statistics.
- [!] Using random row splits when the same customer appears across multiple months, leaking customer identity across folds.

### Verification Checklist
- [ ] Point-in-time feature dictionary with cutoff rules and production availability.
- [ ] Leakage-safe Scikit-Learn/Polars feature pipeline code.
- [ ] Split strategy and leakage audit report (confirming zero post-outcome features).
- [ ] Baseline feature importance and null/skew check summary.
