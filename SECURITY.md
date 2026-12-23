# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in `doc-intelligence` (for example, path traversal in file storage, credential leakage in logs, SQL injection, or cross-KB data exposure), please **do not** open a public GitHub issue with exploit details.

Instead, report it privately via GitHub Security Advisories (**Security -> Advisories -> Report a vulnerability** on the repository) or email the maintainer (`lokesharyan24@gmail.com`) with:

- A clear description of the issue and affected component/version
- Steps to reproduce or a minimal proof of concept
- Any suggested mitigation if known

## Security Hygiene Notes for Users

- Never commit `.env` files, API keys (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`), or database dumps (`*.db`, `*.sqlite3`) to version control.
- Use `redact_database_url()` (built into `doc_intelligence.logging`) whenever logging database connection strings.
- Set `DOC_INTEL_STORAGE_DIR` to a dedicated, non-public directory (or `storage_dir=None` to disable saving raw uploaded bytes to disk).
