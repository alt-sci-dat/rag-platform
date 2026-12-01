# Deployment Guide

## Overview

The platform supports three deployment environments: **Development**, **Staging**, and **Production**. Each environment is isolated with separate credentials, databases, and configuration. Promoting a release through these environments is designed to ensure quality and prevent regressions from reaching customers.

## Environments

### Development

The Development environment is used for active feature work. Developers push directly to the `dev` branch. Deployments are triggered automatically on every push and require no approvals. There is no uptime SLA for Development; it may be reset or redeployed at any time.

### Staging

The Staging environment mirrors Production as closely as possible and is used for integration testing, QA sign-off, and performance profiling. Deployments to Staging require one approval from a team lead or QA engineer. The approval must be granted through the **Deployments** dashboard before the pipeline will proceed.

### Production

Deployments to the Production environment require two approvals. The first approval must come from a senior engineer or tech lead, and the second must come from a member of the operations team. Both approvals must be recorded in the deployment dashboard within a 24-hour window; if the window lapses the deployment ticket is closed and a new one must be opened.

Production deployments are only permitted during the designated deployment windows: Tuesday and Thursday between 10:00 and 14:00 UTC, unless an emergency change request has been approved through the incident management process.

## Deployment Pipeline

All deployments are managed through the CI/CD pipeline defined in `.github/workflows/deploy.yml`. The pipeline runs the following stages in order:

1. **Build** — compile assets and run unit tests.
2. **Integration tests** — run end-to-end tests against the target environment.
3. **Approval gate** — wait for the required number of human approvals.
4. **Deploy** — push the new version to the target environment.
5. **Smoke test** — verify that the health endpoint returns `200 OK`.
6. **Notify** — post a deployment summary to the `#deployments` Slack channel.

If any stage fails, the pipeline stops and the on-call engineer is paged.

## Rollbacks

Every successful deployment creates a versioned snapshot. To roll back, open the **Deployments** dashboard, select the target environment, choose a previous snapshot, and click **Rollback**. Rollbacks to Production require the same two-approval process as a forward deployment.

## Configuration Management

Environment-specific configuration is stored in the secrets manager, not in source control. Use the `env:` block in the deployment manifest to reference secrets by name. Never hardcode credentials or connection strings in application code or pipeline configuration files.
