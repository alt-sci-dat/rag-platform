# Authentication and Authorization

## Overview

All API requests must be authenticated. The platform supports two authentication methods: API keys for server-to-server integrations and OAuth 2.0 access tokens for user-delegated access. Choose the method that best fits your architecture.

## API Keys

API keys are long-lived credentials tied to your account. They are generated from the **Settings → API Keys** page and should be stored securely in environment variables or a secrets manager — never committed to version control.

Include your API key in every request using the `Authorization` header:

```
Authorization: Bearer YOUR_API_KEY
```

API keys do not expire automatically, but you can revoke them at any time. We recommend rotating keys on a 90-day cycle as a security best practice. If a key is compromised, revoke it immediately from the dashboard and generate a replacement.

## OAuth 2.0 / Access Tokens

For applications that act on behalf of end users, use the OAuth 2.0 authorization code flow. After a user grants consent, your application exchanges an authorization code for an access token and a refresh token.

Access tokens expire after 60 minutes. Your application must detect a `401 Unauthorized` response and use the refresh token to obtain a new access token without requiring the user to log in again. Refresh tokens are valid for 30 days and are single-use: each refresh operation issues a new refresh token along with the new access token.

### Token Request Example

```http
POST /oauth/token
Content-Type: application/x-www-form-urlencoded

grant_type=authorization_code&code=AUTH_CODE&redirect_uri=https://yourapp.com/callback&client_id=CLIENT_ID&client_secret=CLIENT_SECRET
```

### Refresh Token Request Example

```http
POST /oauth/token
Content-Type: application/x-www-form-urlencoded

grant_type=refresh_token&refresh_token=REFRESH_TOKEN&client_id=CLIENT_ID&client_secret=CLIENT_SECRET
```

## Scopes

Both API keys and access tokens are scoped. You must request only the scopes your application needs. The available scopes are:

| Scope | Description |
|-------|-------------|
| `read:data` | Read access to data endpoints |
| `write:data` | Write access to data endpoints |
| `admin:users` | Manage users in your organization |
| `billing:read` | Read billing information |

## Rate Limiting and Security

Authentication failures return a `401 Unauthorized` status. After five consecutive failures from the same IP within one minute, the IP is temporarily blocked for five minutes. If you believe a block was applied in error, contact security@example.com.

All authentication traffic must occur over HTTPS. Requests over HTTP are rejected with `403 Forbidden`.
