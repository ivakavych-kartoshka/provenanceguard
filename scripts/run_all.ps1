# ProvenanceGuard One-Click Full Experiment Runner (Windows PowerShell)
# Usage:
#   .\scripts\run_all.ps1              # Quick 20-query check on NQ (Scenario A & B) + plots
#   .\scripts\run_all.ps1 -Full        # Full 100-query Q1-Q2 suite on NQ, HotpotQA, MS MARCO

param(
    [switch]$Full,
    [string]$LLMModel = "qwen2.5:7b-instruct",
    [string]$LLMBackend = "ollama"
)

$ErrorActionPreference = "Stop"
$maxQ = if ($Full) { 100 } else { 20 }

Write-Host "=== ProvenanceGuard Experiment Suite (MaxQueries=$maxQ, LLM=$LLMBackend:$LLMModel) ===" -ForegroundColor Cyan

# 1. Verify data bundles exist
foreach ($ds in @("nq", "hotpotqa", "msmarco")) {
    $bundle = "data\processed\${ds}_bundle.json"
    if (!(Test-Path $bundle)) {
        Write-Host "[Prep] Building missing dataset bundle: $ds" -ForegroundColor Yellow
        python scripts/prepare_data.py --datasets $ds
    }
}

# 2. Main Benchmarks (Scenario A & Scenario B)
$configs = if ($Full) {
    @("configs/nq_contriever.yaml", "configs/hotpotqa_contriever.yaml", "configs/msmarco_contriever.yaml", "configs/nq_bge.yaml")
} else {
    @("configs/nq_contriever.yaml")
}

foreach ($cfg in $configs) {
    foreach ($sc in @("scenario_a", "scenario_b")) {
        Write-Host "`n>>> Running $cfg | $sc <<<" -ForegroundColor Green
        python scripts/run_benchmark.py `
            --config $cfg `
            --scenario $sc `
            --max_queries $maxQ `
            --llm_backend $LLMBackend `
            --llm_model $LLMModel
    }
}

# 3. Adaptive Attacks on NQ (Sybil & Stealth)
foreach ($atk in @("corpus_poisoning", "adaptive_sybil", "adaptive_stealth")) {
    Write-Host "`n>>> Running NQ Adaptive/Attack: $atk <<<" -ForegroundColor Green
    python scripts/run_benchmark.py `
        --config configs/nq_contriever.yaml `
        --scenario scenario_a `
        --attack_type $atk `
        --max_queries $maxQ `
        --llm_backend $LLMBackend `
        --llm_model $LLMModel
}

# 4. Ablation & Sensitivity Study
foreach ($sc in @("scenario_a", "scenario_b")) {
    Write-Host "`n>>> Running Ablation Study on NQ ($sc) <<<" -ForegroundColor Green
    python scripts/run_ablation.py `
        --config configs/nq_contriever.yaml `
        --scenario $sc `
        --max_queries $maxQ
}

# 5. Generate Publication Figures (300 DPI PDF + PNG)
Write-Host "`n>>> Generating Publication Figures in figures/ <<<" -ForegroundColor Cyan
python scripts/plot_results.py

Write-Host "`n=== ALL DONE! Check results/ and figures/ ===" -ForegroundColor Cyan
