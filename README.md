# Leakage-Safe Feature Engineering for Tabular Machine Learning (Kỹ thuật đặc trưng chống rò rỉ dữ liệu cho Machine Learning dạng bảng)

> **Category / Danh mục:** Data Analytics & Spreadsheets | **Repository:** `vbc-official/dat-feature-engineering-tabular-ml` | **License:** MIT

- **EN:** Designs and validates predictive features for tabular ML models (churn, credit risk, propensity, demand) while strictly enforcing temporal cutoffs and pipeline-based preprocessing to prevent data leakage.
- **VI:** **Kỹ thuật đặc trưng chống rò rỉ dữ liệu cho Machine Learning dạng bảng** - Thiết kế và kiểm chứng đặc trưng dự báo cho mô hình ML dạng bảng (churn, rủi ro tín dụng, nhu cầu) với quy tắc cắt mốc thời gian nghiêm ngặt và pipeline tiền xử lý chống rò rỉ dữ liệu.

---

## 1. Overview & Core Capabilities / Tổng quan & Chức năng

This bilingual SEO skill equips AI agents and practitioners with a complete, repeatable execution workflow for **Leakage-Safe Feature Engineering for Tabular Machine Learning** (**Kỹ thuật đặc trưng chống rò rỉ dữ liệu cho Machine Learning dạng bảng**):
1. **Input Schema Enforcement / Kiểm tra đầu vào:** Validates 4 required input fields before execution begins.
2. **Structured 5-Step Workflow / Quy trình 5 bước chuẩn:** Guides execution from discovery and standards checks through final deliverable generation.
3. **Guardrails & Quality Gate / Kiểm soát chất lượng:** Enforces domain rules, highlights common failure modes, and provides a 4-item verification checklist.

## 2. When to Use & Sample Prompts / Khi nào sử dụng & Câu lệnh mẫu

- Preparing features from transactional, event, or demographic tables for XGBoost, LightGBM, CatBoost, or linear models.
- Auditing a high-accuracy prototype model that suspiciously drops in production due to target leakage.
- Building reproducible Scikit-Learn or Polars feature pipelines with proper train/validation/test isolation.

**Sample Prompts (EN / VI):**
- *"Use `dat-feature-engineering-tabular-ml` to execute Leakage-Safe Feature Engineering for Tabular Machine Learning for my current project."*
- *"Áp dụng skill `dat-feature-engineering-tabular-ml` (Kỹ thuật đặc trưng chống rò rỉ dữ liệu cho Machine Learning dạng bảng) cho dự án hiện tại và xuất checklist nghiệm thu."*
- *"Generate the required input template and verification checklist for Leakage-Safe Feature Engineering for Tabular Machine Learning."*

## 3. Core Principles & Standards / Nguyên tắc & Tiêu chuẩn

- Point-in-time correctness is mandatory: every feature for prediction time T must use strictly data observed at or before T.
- Fit all stateful transformers (imputers, scalers, target encoders, PCA) exclusively on the training fold inside a Pipeline.
- Verify feature availability at inference time in production before including it in training.

## 4. Required Inputs / Dữ liệu đầu vào

| Input Field | Requirement & Format |
| :--- | :--- |
| **Target & Prediction Timing** | What is being predicted, exact label window, and the decision timestamp T. |
| **Source Tables** | Entity attributes and timestamped event/transaction logs. |
| **Model Family** | Tree-based (LightGBM/XGBoost) vs linear/neural (determines scaling and encoding needs). |
| **Split Strategy** | Time-based split, group-based split (by customer_id), or stratified split. |

**Sample JSON Payload (`input.json`):**
```json
{
  "Target & Prediction Timing": "<What is being predicted, exact label window, and>",
  "Source Tables": "<Entity attributes and timestamped event/transact>",
  "Model Family": "<Tree-based (LightGBM/XGBoost) vs linear/neural (>",
  "Split Strategy": "<Time-based split, group-based split (by customer>"
}
```

## 5. Step-by-Step Workflow / Quy trình thực hiện từng bước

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

## 6. Rules, Formulas & Guardrails / Quy tắc & Định mức kiểm soát

- Temporal Guard: feature_event_timestamp <= prediction_cutoff_timestamp < label_window_end.
- Ratio Trend Feature = (value_last_30d + eps) / (value_prev_60d / 2 + eps) to capture momentum without division by zero.
- Pipeline Rule: NEVER call fit_transform() on the full dataset before train_test_split().

## 7. Common Pitfalls & Verification Checklist / Lỗi thường gặp & Checklist nghiệm thu

### Common Pitfalls to Avoid
- [!] Using a customer's current 'account_status' or 'total_lifetime_orders' computed today to predict churn 6 months ago.
- [!] Applying StandardScaler or TargetEncoder before splitting into train/test, leaking validation statistics.
- [!] Using random row splits when the same customer appears across multiple months, leaking customer identity across folds.

### Verification Checklist
- [ ] Point-in-time feature dictionary with cutoff rules and production availability.
- [ ] Leakage-safe Scikit-Learn/Polars feature pipeline code.
- [ ] Split strategy and leakage audit report (confirming zero post-outcome features).
- [ ] Baseline feature importance and null/skew check summary.

## 8. Installation & Repository Layout / Hướng dẫn Cài đặt & Cấu trúc Kho

### Quick Install / Cài đặt nhanh
```bash
git clone https://github.com/vbc-official/dat-feature-engineering-tabular-ml.git
```

- **Antigravity Plugin:** Copy this repository into `%USERPROFILE%\.gemini\config\plugins\dat-feature-engineering-tabular-ml` (Windows) or `~/.gemini/config/plugins/dat-feature-engineering-tabular-ml` (macOS/Linux).
- **Standalone Skill (Antigravity / Claude Code / Codex / Cursor / Gemini CLI):** Copy `skills/dat-feature-engineering-tabular-ml/` into `.agents/skills/dat-feature-engineering-tabular-ml` or `.claude/skills/dat-feature-engineering-tabular-ml`.

### Repository Layout / Cấu trúc tệp
```text
dat-feature-engineering-tabular-ml/
├── SKILL.md                              # Bilingual EN/VI agent instruction specification
├── skills/dat-feature-engineering-tabular-ml/SKILL.md         # Plugin-compatible skill path
├── plugin.json                           # Antigravity plugin manifest
├── README.md                             # Bilingual EN/VI user & SEO guide
└── assets/icon.svg
```

## License / Giấy phép

MIT License - Copyright (c) 2026 Vietnam Enterprise Community Development Co., Ltd. (VBC).
