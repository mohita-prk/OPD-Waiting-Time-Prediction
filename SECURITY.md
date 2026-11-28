# Security policy

## Scope

OPD Pulse is a demonstration. It runs on synthetic data only: there are no real patients, no real hospital and no real personal data in the repository, the database or the logs. Nothing here should be deployed in front of real patients without a separate security and privacy review.

## Supported versions

| Version | Supported |
|---|---|
| 3.x (current: 3.0.0) | yes |
| earlier than 3.0 | no |

## How to report a vulnerability

Please do not open a public issue for a vulnerability.

1. Use GitHub's private vulnerability reporting for this repository (the "Report a vulnerability" button under the repository's Security tab), if it is enabled for the repository.
2. If it is not available, contact the repository owners through the contact details on their GitHub profiles and ask for a private channel before you send any detail.

Please include what you found, how to reproduce it, the version, and your assessment of the impact.

## What to expect

These are targets, not promises. This is a small project without a dedicated security team.

- We aim to acknowledge a report within 7 days.
- We aim to give a first assessment within 30 days, and to tell you what we plan to do.
- We aim to fix confirmed issues or document a mitigation within 90 days, and we will credit reporters who want credit.

If you hear nothing within those times, please send a reminder through the same channel.

## What is covered

- The API in `app/api/` (the public `/predict` endpoint, and the staff endpoints `/feedback`, `/metrics`, `/shadow` and `/model`).
- The container image and the Kubernetes manifests (`Dockerfile`, `k8s/`).
- The handling of keys and secrets, and the application log.

How access control works today:

- Staff endpoints need an `X-API-Key` header. Only the SHA-256 of each valid key is configured (`OPD_API_KEY_SHA256`), keys are compared in constant time, and with no key configured the staff endpoints refuse every request.
- The choice of the `X-API-Key` header name and the choice to store only hashes of keys are our design decisions. They have **not** been verified against the OWASP API Security page, so do not read them as an OWASP-confirmed recommendation.
- Application logs are one JSON object per line with an allow-list of keys. They contain no request fields and no keys (`tests/api/test_logging.py`).

## What is out of scope

- **Rate limiting.** The API has none. The OWASP API4 risk is recorded as a known residual risk in `docs/RISK_REGISTER.md`. Reports that only say "there is no rate limit" are already known.
- Denial of service by volume, social engineering, and physical access.
- Any issue that needs real patient data: there is none.
- Third-party software we depend on, unless our use of it creates the problem. Report those to their maintainers.
- The `/docs` and `/openapi.json` pages are off unless `OPD_ENABLE_DOCS=1` is set; running with `OPD_AUTH_DISABLED=1` is for local development and is not a vulnerability when it is set deliberately.

## Known limitations

From `results/k8s/README.md`, `results/security/` and the project notes:

- Single node: nothing shows node failure, autoscaling or multi-zone behaviour.
- The in-cluster database runs on a `hostpath` volume. That is acceptable for a demo only; a real deployment would use a managed Postgres.
- While the database is down, log records wait in an outbox file on the pod's own `emptyDir`. If that pod is deleted before the database returns, those records are lost.
- The Postgres image is referenced by tag and is not pinned by digest. The API base image is pinned by digest.
- There is no Kubernetes NetworkPolicy. It was left out on purpose because enforcement by the cluster's network plugin was not verified, and a policy that is not enforced would be false assurance.
- No rate limiting (see above).
- The web image is not deployed to the cluster and has no scan result in `results/security/`.
- The model files are loaded with a method that trusts our own build; manifest hashes detect changes but are not signatures.

Scan results for the API image are in `results/security/` (Trivy report and a CycloneDX SBOM). A clean scan means no HIGH or CRITICAL finding with an available fix at the time of the scan; it is not a guarantee.
