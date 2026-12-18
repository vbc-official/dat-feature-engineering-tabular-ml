<#
.SYNOPSIS
PowerShell runner for standalone skill repository dat-feature-engineering-tabular-ml.
#>
[CmdletBinding()]
param(
    [ValidateSet('Info', 'Checklist', 'Template', 'Validate', 'InstallLocal', 'Playbook')]
    [string]$Mode = 'Info',
    [string]$Path = '',
    [string]$TargetDir = '.agents/skills/dat-feature-engineering-tabular-ml'
)

$ErrorActionPreference = 'Stop'
$SkillId = '225'
$SkillSlug = 'dat-feature-engineering-tabular-ml'
$RepoUrl = 'https://github.com/vbc-official/dat-feature-engineering-tabular-ml.git'

$RequiredInputs = @(
    @{ Field = 'Target & Prediction Timing'; Detail = 'What is being predicted, exact label window, and the decision timestamp T.' },
    @{ Field = 'Source Tables'; Detail = 'Entity attributes and timestamped event/transaction logs.' },
    @{ Field = 'Model Family'; Detail = 'Tree-based (LightGBM/XGBoost) vs linear/neural (determines scaling and encoding needs).' },
    @{ Field = 'Split Strategy'; Detail = 'Time-based split, group-based split (by customer_id), or stratified split.' }
)
$Checklist = @(
    'Point-in-time feature dictionary with cutoff rules and production availability.',
    'Leakage-safe Scikit-Learn/Polars feature pipeline code.',
    'Split strategy and leakage audit report (confirming zero post-outcome features).',
    'Baseline feature importance and null/skew check summary.'
)

$WorkflowSteps = @(
    @{ Step = 'Lock Prediction Cutoff and Split Strategy'; Actions = @('Define the exact prediction timestamp T and label horizon (e.g., features <= T, churn label in (T, T+30d]).', 'Choose a leak-free split (out-of-time validation for temporal tasks; GroupKFold if one entity has multiple rows).') },
    @{ Step = 'Engineer Point-in-Time Behavioral Features'; Actions = @('Compute rolling window aggregations (7d, 30d, 90d counts, sums, means, trends/ratios) strictly filtered to event_ts <= T.', 'Create domain ratios (e.g., recent_30d_spend / avg_90d_spend, days_since_last_login) and missingness indicator flags.') },
    @{ Step = 'Audit for Target and Temporal Leakage'; Actions = @('Check every feature against a leakage checklist: ''Could this column only exist after the outcome occurred?'' (e.g., cancellation_reason, refund_date).', 'Inspect top feature importances on a quick baseline; any single feature giving >0.98 AUC is almost always leakage.') },
    @{ Step = 'Configure Fold-Safe Encoding and Scaling'; Actions = @('Wrap numeric imputation/scaling and categorical encoding (One-Hot, Ordinal, or out-of-fold Target Encoding) inside sklearn ColumnTransformer/Pipeline.', 'Handle unseen categories in test/production gracefully (handle_unknown=''ignore'' or explicit rare-bucket).') },
    @{ Step = 'Document Feature Contract and Production Parity'; Actions = @('Record exact SQL/Python definitions, null defaults, and latency constraints for each feature.', 'Run a training-serving skew check comparing feature distributions between offline train and live scoring.') }
)
$Rules = @(
    'Temporal Guard: feature_event_timestamp <= prediction_cutoff_timestamp < label_window_end.',
    'Ratio Trend Feature = (value_last_30d + eps) / (value_prev_60d / 2 + eps) to capture momentum without division by zero.',
    'Pipeline Rule: NEVER call fit_transform() on the full dataset before train_test_split().'
)

switch ($Mode) {
    'Info' {
        [PSCustomObject]@{
            Id = $SkillId
            Slug = $SkillSlug
            Title = 'Leakage-Safe Feature Engineering for Tabular Machine Learning'
            Category = 'Data Analytics & Spreadsheets'
            RequiredInputs = $RequiredInputs.Count
            ChecklistItems = $Checklist.Count
            CloneCommand = "git clone $RepoUrl $TargetDir"
        } | Format-List
    }
    'Checklist' {
        for ($i = 0; $i -lt $Checklist.Count; $i++) {
            Write-Output ("{0}. [ ] {1}" -f ($i + 1), $Checklist[$i])
        }
    }
    'Playbook' {
        Write-Output "Playbook for $SkillSlug ($SkillId)"
        for ($i = 0; $i -lt $WorkflowSteps.Count; $i++) {
            Write-Output ("{0}. {1}" -f ($i + 1), $WorkflowSteps[$i].Step)
            foreach ($act in $WorkflowSteps[$i].Actions) { Write-Output "   - $act" }
        }
        Write-Output "Rules:"
        foreach ($r in $Rules) { Write-Output "  * $r" }
    }
    'Template' {
        $outPath = if ($Path) { $Path } else { "$SkillSlug-input.json" }
        $tpl = [ordered]@{}
        foreach ($item in $RequiredInputs) { $tpl[$item.Field] = '' }
        $tpl | ConvertTo-Json -Depth 4 | Set-Content -Path $outPath -Encoding UTF8
        Write-Output "Created template at $outPath"
    }
    'Validate' {
        if (-not $Path -or -not (Test-Path $Path)) { throw "Provide an existing JSON file via -Path." }
        $payload = Get-Content -Path $Path -Raw -Encoding UTF8 | ConvertFrom-Json
        $missing = @()
        $present = @()
        foreach ($item in $RequiredInputs) {
            $f = $item.Field
            $val = $payload.$f
            if ($null -eq $val -or [string]::IsNullOrWhiteSpace([string]$val)) { $missing += $f } else { $present += $f }
        }
        [PSCustomObject]@{ Skill = $SkillSlug; Ready = ($missing.Count -eq 0); Present = $present; Missing = $missing } | ConvertTo-Json -Depth 4
        if ($missing.Count -gt 0) { exit 2 }
    }
    'InstallLocal' {
        git clone $RepoUrl $TargetDir
    }
}
