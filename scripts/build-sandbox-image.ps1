# Build and smoke-test the TacoAgent command sandbox image.
#
# Examples:
#   pwsh scripts/build-sandbox-image.ps1
#   pwsh scripts/build-sandbox-image.ps1 -Tag tacoagent-sandbox:0.1.0
#   pwsh scripts/build-sandbox-image.ps1 -BaseImage registry.local/python:3.12-slim
#   pwsh scripts/build-sandbox-image.ps1 -Push -SkipSmokeTest
#
# The smoke test runs the image with the same hardening flags used at runtime:
# no network, read-only root, dropped capabilities, non-root user.

param(
    [string]$Tag = "tacoagent-sandbox:latest",
    [string]$Platform = "",
    [string]$BaseImage = "",
    [switch]$NoCache,
    [switch]$Push,
    [switch]$SkipSmokeTest
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$context = Join-Path $root "docker\sandbox"
$dockerfile = Join-Path $context "Dockerfile"

if (-not (Test-Path $dockerfile)) {
    throw "Dockerfile not found: $dockerfile"
}
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    throw "docker CLI not found on PATH"
}

& docker info --format "{{.ServerVersion}}" *> $null
if ($LASTEXITCODE -ne 0) {
    throw "Docker daemon is not reachable. Start Docker Desktop and retry."
}

$buildArgs = @("build", "-f", $dockerfile, "-t", $Tag)
if ($Platform) {
    $buildArgs += @("--platform", $Platform)
}
if ($NoCache) {
    $buildArgs += "--no-cache"
}
if ($BaseImage) {
    $buildArgs += @("--build-arg", "BASE_IMAGE=$BaseImage")
}
$buildArgs += $context

Write-Host ("[build] docker " + ($buildArgs -join " "))
& docker @buildArgs
if ($LASTEXITCODE -ne 0) {
    throw "docker build failed with exit code $LASTEXITCODE"
}

if ($Push) {
    Write-Host "[push] $Tag"
    & docker push $Tag
    if ($LASTEXITCODE -ne 0) {
        throw "docker push failed with exit code $LASTEXITCODE"
    }
}

if (-not $SkipSmokeTest) {
    Write-Host "[smoke] running with production hardening flags"
    $smokeArgs = @(
        "run", "--rm",
        "--network", "none",
        "--read-only",
        "--tmpfs", "/tmp:rw,size=64m",
        "--tmpfs", "/run:rw,size=8m",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--pids-limit", "256",
        "--memory", "1g",
        "--cpus", "1.0",
        "--user", "65534:65534",
        "-e", "HOME=/tmp",
        "-w", "/tmp",
        $Tag,
        "sh", "-lc",
        "python --version && git --version && id -u | grep -qx 65534"
    )
    & docker @smokeArgs
    if ($LASTEXITCODE -ne 0) {
        throw "sandbox smoke test failed"
    }
}

Write-Host "[done] image: $Tag"
& docker image inspect $Tag --format "id={{.Id}} size={{.Size}}"

Write-Host ""
Write-Host "Enable the sandbox for TacoAgent:"
Write-Host "  `$env:TACO_SANDBOX_MODE='container'"
Write-Host "  `$env:TACO_SANDBOX_IMAGE='$Tag'"
