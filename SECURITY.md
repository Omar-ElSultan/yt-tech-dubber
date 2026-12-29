# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `2.2.x` | Yes |

## Security Architecture

- **Encrypted Keys at Rest:** API keys saved through Studio Settings are encrypted via **Windows DPAPI** (`CryptProtectData`, scoped to the current Windows user) with an automatic **Fernet** fallback on non-DPAPI environments.
- **Local-Origin Guard:** Sensitive local routes (`/api/system/*`, `/api/library/*`, `/api/jobs/*`) reject non-localhost `Origin` headers with `HTTP 403`.
- **Recursive Secret Redaction:** `src/infra/diagnostics.py` redacts API key patterns and encrypted tokens across `app.log`, `issues.log`, `events.jsonl`, and HTTP 500 responses.
- **Release Leak Guard:** `build_installer.py` scans release outputs for forbidden secret prefixes prior to packaging.

## Reporting a Vulnerability

Please do **not** open a public GitHub issue with exploit details. Report security concerns privately to:

- **Email:** `omar.elsultan.dev@gmail.com`

Include steps to reproduce, affected modules, and potential impact.
