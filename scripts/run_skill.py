#!/usr/bin/env python3
"""Python runner and input validator for dat-feature-engineering-tabular-ml."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

SKILL_SPEC: Dict[str, Any] = json.loads(r"""{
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
}""")


def build_template() -> Dict[str, str]:
    """Create starter JSON keyed by every required field."""
    return {item["field"]: "" for item in SKILL_SPEC["inputsRequired"]}


def validate_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Validate input JSON against required fields."""
    missing: List[str] = []
    present: List[str] = []
    for item in SKILL_SPEC["inputsRequired"]:
        field = item["field"]
        val = payload.get(field)
        if val is None or (isinstance(val, str) and not val.strip()):
            missing.append(field)
        else:
            present.append(field)
    total = len(SKILL_SPEC["inputsRequired"])
    score = round((len(present) / total) * 100, 1) if total else 100.0
    return {
        "skill": SKILL_SPEC["slug"],
        "ready": len(missing) == 0,
        "readinessPercent": score,
        "presentFields": present,
        "missingFields": missing,
    }


def render_runbook(payload: Dict[str, Any]) -> str:
    """Render structured Markdown runbook from supplied inputs."""
    lines = [
        f"# Runbook: [{SKILL_SPEC['id']}] {SKILL_SPEC['title']}",
        f"- Category: {SKILL_SPEC['category']}",
        "",
        "## Provided Inputs",
    ]
    for item in SKILL_SPEC["inputsRequired"]:
        field = item["field"]
        lines.append(f"- **{field}**: {payload.get(field, '<missing>')}")
    lines.append("")
    lines.append("## Workflow Steps")
    for idx, step in enumerate(SKILL_SPEC["workflowSteps"], start=1):
        lines.append(f"{idx}. **{step['stepTitle']}**")
        for act in step["actions"]:
            lines.append(f"   - {act}")
    lines.append("")
    lines.append("## Checklist")
    for chk in SKILL_SPEC["checklist"]:
        lines.append(f"- [ ] {chk}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=f"Runner for {SKILL_SPEC['slug']}")
    parser.add_argument("--info", action="store_true")
    parser.add_argument("--checklist", action="store_true")
    parser.add_argument("--template", metavar="FILE")
    parser.add_argument("--validate", metavar="FILE")
    parser.add_argument("--runbook", metavar="FILE")
    args = parser.parse_args()

    if args.template:
        out_path = Path(args.template)
        out_path.write_text(json.dumps(build_template(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote starter input template to {out_path}")
        return 0
    if args.validate:
        data = json.loads(Path(args.validate).read_text(encoding="utf-8"))
        report = validate_payload(data)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["ready"] else 2
    if args.runbook:
        data = json.loads(Path(args.runbook).read_text(encoding="utf-8"))
        print(render_runbook(data))
        return 0
    if args.checklist:
        for idx, chk in enumerate(SKILL_SPEC["checklist"], start=1):
            print(f"{idx}. [ ] {chk}")
        return 0

    print(json.dumps({
        "id": SKILL_SPEC["id"],
        "slug": SKILL_SPEC["slug"],
        "title": SKILL_SPEC["title"],
        "category": SKILL_SPEC["category"],
        "requiredInputCount": len(SKILL_SPEC["inputsRequired"]),
        "workflowStepCount": len(SKILL_SPEC["workflowSteps"]),
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
