<#
.SYNOPSIS
  Creates the two Kubernetes secrets the OPD Pulse manifests expect, without ever writing them to git.

.DESCRIPTION
  opd-db-credentials  POSTGRES_USER, POSTGRES_PASSWORD, POSTGRES_DB, DATABASE_URL
  opd-api-keys        OPD_API_KEY_SHA256 (sha256 hex of the API key; the key itself is never stored)

  Inputs (environment variables, both optional):
    OPD_DB_PASSWORD  database password; 24 random letters/digits are generated when unset
    OPD_API_KEY      API key clients send in X-API-Key; generated when unset and printed ONCE

  The namespace must exist first:  kubectl apply -f k8s/00-namespace.yaml
  -DryRun builds the objects with `kubectl --dry-run=client` and applies nothing.

  Note: kubectl receives the values as command-line arguments (--from-literal), so they are visible
  to other local users of this machine for a moment. Acceptable for a demo cluster, not for shared hosts.
#>
[CmdletBinding()]
param(
    [string]$Namespace = "opd",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

function New-RandomString([int]$Length) {
    $chars = [char[]]"abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    $bytes = New-Object byte[] $Length
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    try { $rng.GetBytes($bytes) } finally { $rng.Dispose() }
    -join ($bytes | ForEach-Object { $chars[$_ % $chars.Length] })
}

function Get-Sha256Hex([string]$Text) {
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $hash = $sha.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($Text))
    } finally { $sha.Dispose() }
    -join ($hash | ForEach-Object { $_.ToString("x2") })
}

$dbUser = "opd"
$dbName = "opd"

$dbPassword = $env:OPD_DB_PASSWORD
if ([string]::IsNullOrEmpty($dbPassword)) {
    $dbPassword = New-RandomString 24
    Write-Host "OPD_DB_PASSWORD not set: generated a random database password (not printed)."
}

$apiKey = $env:OPD_API_KEY
$generatedKey = $false
if ([string]::IsNullOrEmpty($apiKey)) {
    $apiKey = New-RandomString 40
    $generatedKey = $true
}

$apiKeySha = Get-Sha256Hex $apiKey
$passwordInUrl = [System.Uri]::EscapeDataString($dbPassword)
$databaseUrl = "postgresql+psycopg://${dbUser}:${passwordInUrl}@opd-db:5432/${dbName}"

function Set-OpdSecret([string]$Name, [string[]]$Literals) {
    $createArgs = @("-n", $Namespace, "create", "secret", "generic", $Name) + $Literals +
        @("--dry-run=client", "-o", "yaml")
    $applyArgs = @("apply", "-f", "-")
    if ($DryRun) { $applyArgs = @("apply", "--dry-run=client", "-f", "-") }
    $yaml = & kubectl @createArgs
    if ($LASTEXITCODE -ne 0) { throw "kubectl create secret $Name failed" }
    $yaml | & kubectl @applyArgs
    if ($LASTEXITCODE -ne 0) { throw "kubectl apply secret $Name failed" }
}

Set-OpdSecret "opd-db-credentials" @(
    "--from-literal=POSTGRES_USER=$dbUser",
    "--from-literal=POSTGRES_PASSWORD=$dbPassword",
    "--from-literal=POSTGRES_DB=$dbName",
    "--from-literal=DATABASE_URL=$databaseUrl"
)
Set-OpdSecret "opd-api-keys" @("--from-literal=OPD_API_KEY_SHA256=$apiKeySha")

if ($generatedKey) {
    Write-Host ""
    Write-Host "Generated API key (shown once, only its sha256 is stored in the cluster):"
    Write-Host $apiKey
}
