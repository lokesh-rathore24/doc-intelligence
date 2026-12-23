# Production Incident Response Runbook

## Severity Classification

| Severity | Impact Definition | Initial Response Target | Status Cadence |
| --- | --- | --- | --- |
| **SEV-1** | Complete service outage or data-loss risk affecting >25% of tenants | 15 minutes | Every 30 minutes |
| **SEV-2** | Degraded API latency (>2s p99) or partial subsystem failure | 30 minutes | Every 60 minutes |
| **SEV-3** | Non-critical background job delays or single-tenant configuration error | 4 business hours | Daily |
| **SEV-4** | Cosmetic UI defect or documentation inaccuracy | Next sprint | As resolved |

## Triage Checklist

1. Acknowledge the on-call page and declare an incident channel.
2. Assign an **Incident Commander (IC)** and a **Communications Lead**.
3. Check recent deployments, feature flag changes, and upstream dependency health.
4. Mitigate customer impact first (rollback, traffic shift, or circuit breaker toggle) before root-cause deep dives.

## Post-Incident Review

Every SEV-1 and SEV-2 incident requires a blameless postmortem published within 48 hours of resolution, capturing timeline, contributing factors, and tracked preventive action items.
