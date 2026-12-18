import fs from "node:fs";
import path from "node:path";

export interface SkillInputSpec {
  field: string;
  detail: string;
}

export interface WorkflowStepSpec {
  stepTitle: string;
  actions: string[];
}

export interface SkillSpecification {
  id: string;
  slug: string;
  title: string;
  description: string;
  category: string;
  language: string;
  inputsRequired: SkillInputSpec[];
  workflowSteps: WorkflowStepSpec[];
  rules: string[];
  pitfalls: string[];
  checklist: string[];
}

export interface ValidationSummary {
  slug: string;
  ready: boolean;
  readinessPercent: number;
  presentFields: string[];
  missingFields: string[];
}

export const SKILL_SPEC: SkillSpecification = {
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

export function createInputTemplate(): Record<string, string> {
  const template: Record<string, string> = {};
  for (const item of SKILL_SPEC.inputsRequired) {
    template[item.field] = "";
  }
  return template;
}

export function validateSkillInput(payload: Record<string, unknown>): ValidationSummary {
  const presentFields: string[] = [];
  const missingFields: string[] = [];
  for (const item of SKILL_SPEC.inputsRequired) {
    const raw = payload[item.field];
    const hasValue = raw !== undefined && raw !== null && String(raw).trim().length > 0;
    if (hasValue) presentFields.push(item.field);
    else missingFields.push(item.field);
  }
  const total = SKILL_SPEC.inputsRequired.length;
  const readinessPercent = total > 0 ? Math.round((presentFields.length / total) * 1000) / 10 : 100;
  return { slug: SKILL_SPEC.slug, ready: missingFields.length === 0, readinessPercent, presentFields, missingFields };
}

function runCli(): void {
  const args = process.argv.slice(2);
  if (args.includes("--checklist")) {
    console.log(SKILL_SPEC.checklist.map((item, idx) => `${idx + 1}. [ ] ${item}`).join("\n"));
    return;
  }
  const tplIdx = args.indexOf("--template");
  if (tplIdx !== -1 && args[tplIdx + 1]) {
    const outPath = path.resolve(args[tplIdx + 1]);
    fs.writeFileSync(outPath, JSON.stringify(createInputTemplate(), null, 2) + "\n", "utf8");
    console.log("Wrote template:", outPath);
    return;
  }
  const valIdx = args.indexOf("--validate");
  if (valIdx !== -1 && args[valIdx + 1]) {
    const parsed = JSON.parse(fs.readFileSync(path.resolve(args[valIdx + 1]), "utf8")) as Record<string, unknown>;
    const result = validateSkillInput(parsed);
    console.log(JSON.stringify(result, null, 2));
    if (!result.ready) process.exitCode = 2;
    return;
  }
  console.log(JSON.stringify({
    id: SKILL_SPEC.id,
    slug: SKILL_SPEC.slug,
    title: SKILL_SPEC.title,
    category: SKILL_SPEC.category,
    inputs: SKILL_SPEC.inputsRequired.map((x) => x.field),
  }, null, 2));
}

if (process.argv[1] && process.argv[1].endsWith("skill_runner.ts")) {
  runCli();
}
