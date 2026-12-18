#!/usr/bin/env node
"use strict";

const fs = require("fs");
const path = require("path");

const SKILL_SPEC = {
  "id": "225",
  "slug": "dat-feature-engineering-tabular-ml",
  "title": "Leakage-Safe Feature Engineering for Tabular Machine Learning",
  "description": "Designs and validates predictive features for tabular ML models (churn, credit risk, propensity, demand) while strictly enforcing temporal cutoffs and pipeline-based preprocessing to prevent data leakage.",
  "category": "Data Analytics & Spreadsheets",
  "language": "en",
  "nd30Compliant": false,
  "inputsRequired": [
    {
      "field": "Target & Prediction Timing",
      "detail": "What is being predicted, exact label window, and the decision timestamp T."
    },
    {
      "field": "Source Tables",
      "detail": "Entity attributes and timestamped event/transaction logs."
    },
    {
      "field": "Model Family",
      "detail": "Tree-based (LightGBM/XGBoost) vs linear/neural (determines scaling and encoding needs)."
    },
    {
      "field": "Split Strategy",
      "detail": "Time-based split, group-based split (by customer_id), or stratified split."
    }
  ],
  "workflowSteps": [
    {
      "stepTitle": "Lock Prediction Cutoff and Split Strategy",
      "actions": [
        "Define the exact prediction timestamp T and label horizon (e.g., features <= T, churn label in (T, T+30d]).",
        "Choose a leak-free split (out-of-time validation for temporal tasks; GroupKFold if one entity has multiple rows)."
      ]
    },
    {
      "stepTitle": "Engineer Point-in-Time Behavioral Features",
      "actions": [
        "Compute rolling window aggregations (7d, 30d, 90d counts, sums, means, trends/ratios) strictly filtered to event_ts <= T.",
        "Create domain ratios (e.g., recent_30d_spend / avg_90d_spend, days_since_last_login) and missingness indicator flags."
      ]
    },
    {
      "stepTitle": "Audit for Target and Temporal Leakage",
      "actions": [
        "Check every feature against a leakage checklist: 'Could this column only exist after the outcome occurred?' (e.g., cancellation_reason, refund_date).",
        "Inspect top feature importances on a quick baseline; any single feature giving >0.98 AUC is almost always leakage."
      ]
    },
    {
      "stepTitle": "Configure Fold-Safe Encoding and Scaling",
      "actions": [
        "Wrap numeric imputation/scaling and categorical encoding (One-Hot, Ordinal, or out-of-fold Target Encoding) inside sklearn ColumnTransformer/Pipeline.",
        "Handle unseen categories in test/production gracefully (handle_unknown='ignore' or explicit rare-bucket)."
      ]
    },
    {
      "stepTitle": "Document Feature Contract and Production Parity",
      "actions": [
        "Record exact SQL/Python definitions, null defaults, and latency constraints for each feature.",
        "Run a training-serving skew check comparing feature distributions between offline train and live scoring."
      ]
    }
  ],
  "rules": [
    "Temporal Guard: feature_event_timestamp <= prediction_cutoff_timestamp < label_window_end.",
    "Ratio Trend Feature = (value_last_30d + eps) / (value_prev_60d / 2 + eps) to capture momentum without division by zero.",
    "Pipeline Rule: NEVER call fit_transform() on the full dataset before train_test_split()."
  ],
  "pitfalls": [
    "Using a customer's current 'account_status' or 'total_lifetime_orders' computed today to predict churn 6 months ago.",
    "Applying StandardScaler or TargetEncoder before splitting into train/test, leaking validation statistics.",
    "Using random row splits when the same customer appears across multiple months, leaking customer identity across folds."
  ],
  "checklist": [
    "Point-in-time feature dictionary with cutoff rules and production availability.",
    "Leakage-safe Scikit-Learn/Polars feature pipeline code.",
    "Split strategy and leakage audit report (confirming zero post-outcome features).",
    "Baseline feature importance and null/skew check summary."
  ]
};

function buildTemplate() {
  const tpl = {};
  for (const item of SKILL_SPEC.inputsRequired) {
    tpl[item.field] = "";
  }
  return tpl;
}

function validateInput(payload) {
  const present = [];
  const missing = [];
  for (const item of SKILL_SPEC.inputsRequired) {
    const val = payload[item.field];
    if (val === undefined || val === null || String(val).trim() === "") missing.push(item.field);
    else present.push(item.field);
  }
  const total = SKILL_SPEC.inputsRequired.length;
  const score = total > 0 ? Math.round((present.length / total) * 1000) / 10 : 100;
  return { slug: SKILL_SPEC.slug, ready: missing.length === 0, readinessPercent: score, presentFields: present, missingFields: missing };
}

function main() {
  const args = process.argv.slice(2);
  const tplIdx = args.indexOf("--template");
  if (tplIdx !== -1 && args[tplIdx + 1]) {
    const target = path.resolve(args[tplIdx + 1]);
    fs.writeFileSync(target, JSON.stringify(buildTemplate(), null, 2) + "\n", "utf8");
    console.log("Created template:", target);
    return;
  }
  const valIdx = args.indexOf("--validate");
  if (valIdx !== -1 && args[valIdx + 1]) {
    const result = validateInput(JSON.parse(fs.readFileSync(path.resolve(args[valIdx + 1]), "utf8")));
    console.log(JSON.stringify(result, null, 2));
    if (!result.ready) process.exitCode = 2;
    return;
  }
  if (args.includes("--checklist")) {
    SKILL_SPEC.checklist.forEach((item, i) => console.log(`${i + 1}. [ ] ${item}`));
    return;
  }
  console.log(JSON.stringify({
    id: SKILL_SPEC.id,
    slug: SKILL_SPEC.slug,
    title: SKILL_SPEC.title,
    category: SKILL_SPEC.category,
    requiredFields: SKILL_SPEC.inputsRequired.map((x) => x.field),
  }, null, 2));
}

if (require.main === module) {
  main();
}

module.exports = { SKILL_SPEC, buildTemplate, validateInput };
