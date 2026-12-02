# Tenants and the audit log

Both products share these platform modules (`packages/platform`): `ragplatform.tenancy`, `ragplatform.audit`, `ragplatform.db` and the admin routes in `ragplatform.admin`.

## Tenants

A tenant is one client organisation. Every signed-in user belongs to exactly one, taken from their token:

| Setting | Meaning |
| --- | --- |
| `OIDC_TENANT_CLAIM` | Token claim holding the organisation id, e.g. `tid` (Microsoft Entra ID), `org_id`, or a dotted path such as `organization.id`. Empty (default): everyone is in `DEFAULT_TENANT`, which suits a single-client install. |
| `DEFAULT_TENANT` | Tenant id used when no claim is configured (default `default`). |
| `TENANT_MODE` | `open` (default): any tenant named by a valid token is admitted and recorded on first sight. `registered`: only tenants an operator added and has not suspended; needs `DATABASE_URL`. |

A token that lacks the configured claim, or carries an invalid id (ids are 1-64 letters, digits, `.`, `_`, `-`), is refused with 403. A suspended tenant gets 403 on every call.

Operators manage tenants from any API container:

```bash
python -m ragplatform.tenancy add acme "Acme Corp"
python -m ragplatform.tenancy suspend acme
python -m ragplatform.tenancy activate acme
python -m ragplatform.tenancy list
```

What is scoped per tenant today: the audit log, and Doc-Chat's admin views (`/admin/owners` lists and resets only the admin's own tenant's users; new uploads are tagged with the tenant, and older ones count as `default`). Vector data is still separated per user; per-tenant vector partitions come with the retrieval module (phase 4).

## Audit log

Each product records security-relevant actions with who, which tenant, what, when, the outcome and the request id:

| Product | Actions |
| --- | --- |
| Eval RAG | `query`, `index_reload`, `access_denied` |
| Doc-Chat | `upload`, `chat`, `history_clear`, `documents_delete`, `admin_documents_delete`, `access_denied` |

Questions are stored only as a 16-character SHA-256 fingerprint (`question_fp`), never as text. Every event is written as a JSON log line on the `ragplatform.audit` logger; with `DATABASE_URL` set it is also stored in the `audit_events` table (insert-only). A storage failure never fails the request: it is logged and counted in `audit_write_failures_total`.

Tenant admins read their own tenant's events:

```
GET /admin/audit?limit=100&action=upload&actor_id=u_...&before_id=12345
GET /admin/tenant
```

Results are newest first; page with `before_id` set to the smallest `id` of the previous page.

## Database

| Setting | Meaning |
| --- | --- |
| `DATABASE_URL` | SQLAlchemy URL. Postgres in production: `postgresql+psycopg://user:password@host:5432/db`. SQLite for development: `sqlite:///./platform.db`. Unset: no database; tenants come from tokens only and audit events go to the log. |
| `DB_MIGRATE_ON_STARTUP` | Default `true`: each replica applies migrations on startup (Postgres advisory lock, so replicas take turns). Set `false` to run `python -m ragplatform.db upgrade` as a separate deploy step. |

When `DATABASE_URL` is set, `/ready` also checks the database. Postgres in the compose and Kubernetes deployments arrives with the retrieval module (phase 4), which also moves vectors to pgvector.
