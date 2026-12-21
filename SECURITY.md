# Security Policy & Privacy Guarantees

Agent Trace Collector handles raw coding-agent transcripts that routinely touch local filesystem paths, environment configs, repository metadata, and terminal output. Security and privacy isolation are enforced by default across network binding, pre-ingest scrubbing, and export verification.

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `1.10.x` | Yes |
| `< 1.10.0` | Upgrade to `1.10.3+` recommended |

---

## 1. Local-First Network & Transport Architecture

- **Strict Localhost Binding by Default:**
  - **PostgreSQL 16 (`agent-trace-db`):** Always bound exclusively to `127.0.0.1:5433` in `docker-compose.yml` — never exposed to LAN interfaces.
  - **Web Dashboard & REST API (`agent-trace-web`):** Defaults to `BIND_HOST=127.0.0.1` in `.env.example` (`127.0.0.1:8430`). Exposure to Tailscale or LAN interfaces requires explicitly setting `BIND_HOST=0.0.0.0` in `.env`.
  - **Read-Only Host Trace Mounts:** Agent transcript directories (`~/.claude`, `~/.codex`, `~/.local/share/opencode`, `~/.local/share/kilo`, `~/.omp`, `~/.gemini/antigravity-cli/brain`, `~/.copilot`) are mounted read-only (`:ro`) into the background worker container.
- **Authenticated Remote Push (`INGEST_TOKEN`):**
  - Cross-machine trajectory pushes (`POST /api/ingest` from secondary laptops via `laptop/push_traces.py`) require a secret `INGEST_TOKEN` configured in `.env` and validated by the server.
- **Dual HTTP/HTTPS Multiplexing & Trusted TLS:**
  - Port `8430` supports simultaneous HTTP/HTTPS protocol detection with automatic zero-restart certificate hot-reload (`./certs/`).
  - `./scripts/setup-trusted-ssl.sh` provisions either:
    1. **Local Root CA (`--local-ca` / `--trust-macos` / `--use-mkcert`):** 10-year local CA + Apple/Chrome-compliant 365-day Multi-SAN leaf certificates, plus one-tap iOS configuration profiles served at `/api/tls/ca.mobileconfig`.
    2. **Tailscale Official TLS (`--tailscale`):** Zero-install Let's Encrypt certificates for `*.ts.net` MagicDNS domains via `tailscale cert`, with automatic Tailscale IP-to-MagicDNS canonical HTTPS redirects.

---

## 2. Pre-Ingest SFT-Safe Privacy Firewall (`src/privacy.py`)

Raw PII and secrets are scrubbed **at ingest time before trajectories are written to PostgreSQL**, while preserving syntactic validity for downstream model training:

1. **Format-Preserving, Session-Consistent HMAC Surrogates:**
   - Keyed per-session HMAC (`REDACT_SALT` in `.env`) deterministically maps sensitive values to realistic surrogates within a trajectory:
     - Email addresses → `dev1@example.com`, `dev2@example.com`
     - Private LAN, Tailscale, and public IPv4 addresses → `10.10.0.1`, `10.10.0.2` (preserving valid URLs and socket endpoints)
     - Database & Git URI credentials → `scheme://user:local_dev_pw@host`
     - Vendor API keys & tokens (Anthropic, OpenAI, GitHub PAT/OAuth, GitLab, HuggingFace, AWS, Google API/OAuth, Slack, Stripe, Tailscale, npm, PyPI, Docker, JWTs) → prefix-accurate test surrogates (`sk-ant-test0000...`, `sk-test-0000...`, `ghp_0000...`, `AKIA00000000...`)
     - Host home & workspace paths → `/workspace/project`; host OS username → `dev`
   - Preserves safe code artifacts including UUIDs, git commit SHAs, `sha256`/`sha512` lockfile digests, and `localhost`/`127.0.0.1`.
2. **Sensitive File Payload Blanking:**
   - Tool reads and shell outputs referencing `.env*` (excluding `.env.example`/`.env.sample`/`.env.template`), `*.pem`, `*.key`, `*.p12`, `*.pfx`, `.ssh/*`, `.aws/credentials`, `auth.json`, `credentials.json`, and financial statement exports (`.ofx`, `.qif`, `.qbo`, `.qfx`, `.mt940`) have their payloads blanked prior to database storage.
3. **Credential-Write Quarantine (`privacy_quarantine = TRUE`):**
   - Any session in which an `assistant` turn directly emits a live secret or writes to a sensitive credential path is automatically flagged `privacy_quarantine = TRUE` and excluded from dataset exports by default (`filters.exclude_quarantined = true`).
   - When the optional Local LLM Judge is enabled, semantic PII spans (personal names, private organizations, internal hostnames) are auto-scrubbed in-place via deterministic surrogate replacements.
4. **Hard Pre-Export Zero-Leak Gate (`verify_zero_leaks()`):**
   - Every exported record across all 9 dataset formats passes through `verify_zero_leaks()` before being written to `train.jsonl` / `valid.jsonl` / `test.jsonl`. Any record containing an unredacted home path, host username, PEM private key, financial account tag, or vendor secret pattern is rejected and logged in `report.json`.

---

## 3. Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities, authentication bypasses, or privacy-firewall leak vectors.

Instead, report vulnerabilities privately via **GitHub Security Advisories**:

- **Report privately:** <https://github.com/cguldogan/Agent-Trace-Collector/security/advisories/new>

When reporting, please include:
- A minimal synthetic reproduction input (never include real credentials or personal data) demonstrating the bypass or issue.
- The affected component (`src/privacy.py`, `src/server.py`, `src/sft_pipeline.py`, TLS scripts, or Docker configuration) and version (`v1.10.3`).

We aim to acknowledge private reports within **72 hours** and ship a regression-tested patch promptly.
