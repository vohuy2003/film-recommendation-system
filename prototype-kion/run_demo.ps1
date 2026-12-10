[CmdletBinding()]
param(
    [switch]$ImportSample
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    $pythonPath = 'python'
}
if (-not $env:NEO4J_PASSWORD) {
    $neo4jSecret = Read-Host 'Neo4j password' -AsSecureString
    $env:NEO4J_PASSWORD = [System.Net.NetworkCredential]::new('', $neo4jSecret).Password
}
Push-Location -LiteralPath $projectRoot
try {
    & $pythonPath 'prototype-kion\neo4j_demo.py' 'check'
    if ($LASTEXITCODE -ne 0) { throw 'Neo4j check failed. Is the kion-learning instance running?' }
    if ($ImportSample) {
        & $pythonPath 'prototype-kion\neo4j_demo.py' 'import'
        if ($LASTEXITCODE -ne 0) { throw 'Kion sample import failed.' }
    }
    & $pythonPath '-m' 'streamlit' 'run' 'prototype-kion\app_neo4j.py'
    if ($LASTEXITCODE -ne 0) { throw 'Streamlit exited with an error.' }
} finally {
    Pop-Location
}
