param(
    [string]$RunId = "swebench-15m-$(Get-Date -Format 'yyyyMMdd-HHmmss')",
    [switch]$Official,
    [switch]$Resume
)

$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
$outputRoot = Join-Path $projectRoot 'evals\results\swebench-smoke'
$runDirectory = Join-Path $outputRoot $RunId
$logPath = Join-Path $runDirectory 'evaluation.log'
$cacheRoot = Join-Path $outputRoot 'fresh10-actor-completion-funded-20261008\workspaces'

$instances = @(
    'django__django-12708',
    'django__django-12713',
    'django__django-12741',
    'django__django-12754',
    'django__django-12774',
    'django__django-12858',
    'django__django-12965',
    'django__django-13012',
    'django__django-13023',
    'django__django-13028'
)

New-Item -ItemType Directory -Force -Path $runDirectory | Out-Null
Set-Location -LiteralPath $projectRoot

# Disable optional tracing so it does not add network latency to the benchmark.
$env:LANGSMITH_TRACING = 'false'
$env:LANGCHAIN_TRACING_V2 = 'false'

# Reuse previously prepared repositories when available. This avoids GitHub
# TLS/network failures while creating each benchmark workspace.
if (Test-Path -LiteralPath $cacheRoot) {
    $env:TACO_SWE_WORKSPACE_CACHE_ROOT = (Resolve-Path -LiteralPath $cacheRoot).Path
    $env:HF_DATASETS_OFFLINE = '1'
    $env:HF_HUB_OFFLINE = '1'
}

$arguments = @(
    '-m', 'evals.swebench.run_evaluation',
    '--mode', 'single-agent',
    '--limit', '10',
    '--run-id', $RunId,
    '--output-dir', $outputRoot,
    '--instance-timeout', '900',
    '--planner-time-budget', '60',
    '--actor-time-budget', '300',
    '--verifier-time-budget', '120',
    '--max-attempts', '3',
    '--memory-profile', 'node-trimmed',
    '--no-langsmith'
)

foreach ($instance in $instances) {
    $arguments += @('--instance', $instance)
}
if ($Resume) {
    $arguments += '--resume'
}
if ($Official) {
    $arguments += @('--official', '--official-workers', '1', '--official-timeout', '1800')
}

Start-Transcript -LiteralPath $logPath -Append
try {
    & python @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "SWE-bench evaluation exited with code $LASTEXITCODE"
    }
}
finally {
    Stop-Transcript
}

Write-Host "Evaluation finished: $runDirectory"
