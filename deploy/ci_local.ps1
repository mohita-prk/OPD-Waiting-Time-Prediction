<#
.SYNOPSIS
  Runs the same steps as .github/workflows/ci.yml, in the same order, on this machine.

.DESCRIPTION
  This is NOT GitHub: it proves the steps pass here, nothing about GitHub's runners or permissions.
  Steps: actionlint, ruff, pytest with branch coverage and a real Postgres, pip-audit, frontend lint/test/build/audit,
  docker build + container smoke test, Trivy scan + SBOM.
  The output is also written to results/logs/ci_local.txt. The script stops at the first failure and the last line
  of the log records the overall exit code.

  Needs: Docker running, network access (pip-audit, npm, image pulls), the project venv at .venv.
#>
[CmdletBinding()]
param([int]$CoverageFailUnder = 76)

$ErrorActionPreference = "Continue"
$repo = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $repo
$py = Join-Path $repo ".venv\Scripts\python.exe"
$log = Join-Path $repo "results\logs\ci_local.txt"
New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
"# ci_local started $(Get-Date -Format s)  (coverage floor: $CoverageFailUnder)" | Set-Content $log -Encoding utf8

# Add-Content -Encoding utf8 keeps the log one plain encoding (Tee-Object writes UTF-16 on Windows PowerShell 5.1)
function Say($text) { Add-Content -Path $log -Value $text -Encoding utf8; $text | Out-Host }

function Step([string]$Name, [scriptblock]$Body) {
    Say ""
    Say "## $Name"
    $start = Get-Date
    & $Body 2>&1 | ForEach-Object { $line = "$_"; Add-Content -Path $log -Value $line -Encoding utf8; $line } | Out-Host
    $code = $LASTEXITCODE
    Say ("-- exit {0} after {1:N0} s" -f $code, ((Get-Date) - $start).TotalSeconds)
    if ($code -ne 0) {
        Say "# ci_local FAILED at step '$Name'. Overall exit code: $code"
        exit $code
    }
}

# 1. workflow lint (docker)
Step "actionlint (workflow lint)" {
    docker run --rm -v "${repo}:/repo" --workdir /repo rhysd/actionlint:1.7.12 -color .github/workflows/ci.yml
}

# 2. lint
Step "ruff" { & $py -m ruff check src app tests deploy }

# 3. tests with branch coverage, against a real Postgres (the same service the CI job uses)
docker rm -f opdpg-ci 2>$null | Out-Null
docker run -d --rm --name opdpg-ci -p 55433:5432 -e POSTGRES_PASSWORD=test postgres:16-alpine | Out-Null
for ($i = 0; $i -lt 40; $i++) { docker exec opdpg-ci pg_isready -U postgres 2>$null | Out-Null; if ($LASTEXITCODE -eq 0) { break }; Start-Sleep 1 }
$env:OPD_TEST_PG_URL = "postgresql+psycopg://postgres:test@127.0.0.1:55433/postgres"
try {
    Step "pytest + branch coverage (floor $CoverageFailUnder%)" {
        & $py -m pytest -q --cov=src/opd --cov=app --cov-branch --cov-report=term `
            "--cov-report=xml:results/tests/coverage.xml" "--junitxml=results/tests/junit.xml" "--cov-fail-under=$CoverageFailUnder"
    }
} finally {
    docker stop opdpg-ci 2>$null | Out-Null
    Remove-Item Env:OPD_TEST_PG_URL -ErrorAction SilentlyContinue
}

# 4. dependency audit (reads the pinned versions from the hash lock; no resolution, so it works on Windows too)
Step "pip-audit (serving lock)" { & $py -m pip_audit -r requirements/serving.lock --require-hashes --disable-pip --strict }

# 5. frontend
Push-Location (Join-Path $repo "app\frontend")
Step "npm ci" { npm ci }
Step "npm run lint" { npm run lint }
Step "npm test" { npm test }
Step "npm run build" { npm run build }
Step "npm audit (production dependencies)" { npm audit --omit=dev --audit-level=high }
Pop-Location

# 6. image
Step "docker build" { docker build -t opd-pulse-api:3.0 . }
Step "container smoke test (the model loads inside the image)" {
    docker rm -f opd-smoke-ci 2>$null | Out-Null
    docker run -d --name opd-smoke-ci -p 8011:8000 opd-pulse-api:3.0 | Out-Null
    $ok = $false
    for ($i = 0; $i -lt 30; $i++) {
        try { $r = Invoke-RestMethod http://127.0.0.1:8011/ready -TimeoutSec 3; if ($r.status -eq "ready") { $ok = $true; $r | ConvertTo-Json -Compress; break } } catch { }
        Start-Sleep 2
    }
    docker rm -f opd-smoke-ci | Out-Null
    if (-not $ok) { "container never became ready"; $global:LASTEXITCODE = 1 } else { $global:LASTEXITCODE = 0 }
}
$scan = Join-Path $env:TEMP "opd-ci-scan"
New-Item -ItemType Directory -Force $scan | Out-Null
Step "trivy image scan (HIGH/CRITICAL fixable findings fail)" {
    docker save opd-pulse-api:3.0 -o "$scan\api.tar"
    docker run --rm -v "${scan}:/scan" aquasec/trivy:0.76.2 image --input /scan/api.tar --severity HIGH,CRITICAL --ignore-unfixed --exit-code 1
}
Step "trivy SBOM (CycloneDX)" {
    docker run --rm -v "${scan}:/scan" aquasec/trivy:0.76.2 image --input /scan/api.tar --format cyclonedx --output /scan/sbom_api.json
    Copy-Item "$scan\sbom_api.json" (Join-Path $repo "results\security\sbom_api.json") -Force
}

Say ""
Say "# ci_local finished $(Get-Date -Format s). Overall exit code: 0"
exit 0
