#!/usr/bin/env bash
set -euo pipefail

SKILL_ID="225"
SKILL_SLUG="dat-feature-engineering-tabular-ml"
REPO_URL="https://github.com/vbc-official/dat-feature-engineering-tabular-ml.git"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

show_help() {
  cat <<EOF
Usage: bash scripts/quickstart.sh [--info | --inputs | --checklist | --template FILE | --validate FILE | --install DIR]
Skill: [${SKILL_ID}] ${SKILL_SLUG}
EOF
}

show_info() {
  printf 'Skill ID: %s\n' "${SKILL_ID}"
  printf 'Slug:     %s\n' "${SKILL_SLUG}"
  printf 'Repo:     %s\n' "${REPO_URL}"
}

show_inputs() {
  printf 'Required inputs for %s:\n' "${SKILL_SLUG}"
  printf '  - %s: %s\n' "Target & Prediction Timing" "What is being predicted, exact label window, and the decision timestamp T."
  printf '  - %s: %s\n' "Source Tables" "Entity attributes and timestamped event/transaction logs."
  printf '  - %s: %s\n' "Model Family" "Tree-based (LightGBM/XGBoost) vs linear/neural (determines scaling and encoding needs)."
  printf '  - %s: %s\n' "Split Strategy" "Time-based split, group-based split (by customer_id), or stratified split."
}

show_checklist() {
  printf 'Verification checklist for %s:\n' "${SKILL_SLUG}"
  printf '%s\n' "1. [ ] Point-in-time feature dictionary with cutoff rules and production availability."
  printf '%s\n' "2. [ ] Leakage-safe Scikit-Learn/Polars feature pipeline code."
  printf '%s\n' "3. [ ] Split strategy and leakage audit report (confirming zero post-outcome features)."
  printf '%s\n' "4. [ ] Baseline feature importance and null/skew check summary."
}

MODE="${1:---info}"
case "${MODE}" in
  --help|-h) show_help ;;
  --info) show_info ;;
  --inputs) show_inputs ;;
  --checklist) show_checklist ;;
  --template)
    OUT_FILE="${2:-input-template.json}"
    if command -v python >/dev/null 2>&1; then python "${SCRIPT_DIR}/run_skill.py" --template "${OUT_FILE}"; else node "${SCRIPT_DIR}/validate_skill.js" --template "${OUT_FILE}"; fi
    ;;
  --validate)
    IN_FILE="${2:?Missing input JSON file path}"
    if command -v python >/dev/null 2>&1; then python "${SCRIPT_DIR}/run_skill.py" --validate "${IN_FILE}"; else node "${SCRIPT_DIR}/validate_skill.js" --validate "${IN_FILE}"; fi
    ;;
  --install)
    TARGET_DIR="${2:-.agents/skills/${SKILL_SLUG}}"
    git clone "${REPO_URL}" "${TARGET_DIR}"
    ;;
  *)
    show_help
    exit 1
    ;;
esac
