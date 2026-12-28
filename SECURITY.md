# Security Policy

## Reporting a Vulnerability

If you find a security issue in Token Optimiser, please report it privately rather than opening a public issue. Open a GitHub Security Advisory on this repository or reach out directly via the maintainer's GitHub profile (`@AmanKashyapp07`).

## Supported Scope & Known v1 Limitations

Token Optimiser v1 is built for local development, benchmarking, and controlled demo environments, **not** untrusted public multi-tenant hosting. Current known limitations verified in source:

- **Tenant cache mutation auth:** Non-public scope mutations accept an `X-API-Key` header using a plain equality check (not constant-time comparison), also permit any key prefixed with `key-<scope_id>`, skip key validation when `settings.api_key` is unset, and allow `public` scope mutations without a key.
- **Rate limiting:** `RateLimiterMiddleware` stores counters in process memory (not Redis-distributed) and honors an unauthenticated `X-Test-Rate-Limit` header override meant for local testing.
- **Local service bindings:** `docker-compose.yml` runs Redis without authentication and exposes port `6379` to the host; CORS allows `http://127.0.0.1:8080` and `http://localhost:8080` with credentials enabled.
- **Upstream API keys & demo fixtures:** Live mode forwards configured upstream provider credentials from environment variables; never commit `.env` files or real provider keys.

Hardening roadmap for multi-tenant production: remove the key-prefix bypass and test header override, enforce constant-time HMAC/token lookup against a hashed key store, back rate limits with Redis, enable Redis ACL/password auth on an internal Docker network, and require TLS termination at the edge.
