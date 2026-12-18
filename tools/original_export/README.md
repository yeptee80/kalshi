# Original encrypted database export

This is an inactive export-only component. It contains no trading engine,
credentials, or production data. No workflow request is included and no
Railway deployment is triggered by these files.

## Components

- `secure_export.py` streams the frozen `kalshi.db`, plus any
  `kalshi.db-wal` and `kalshi.db-journal`, through AES-256-GCM. The random
  data key is wrapped to a recipient RSA public key of at least 3072 bits
  using OAEP-SHA256. A final authenticated frame detects truncation. The
  encrypted manifest contains sizes and SHA-256 hashes. The exporter opens
  input files read-only and aborts if file identity, size, or modification
  time changes. This does not establish snapshot consistency or prove that
  records absent from the source ever existed.
- `export_server.py` is an export-only HTTP process intended to sit behind
  Railway's HTTPS termination. It serves no database without a valid,
  narrowly bound GitHub Actions OIDC identity. Its one-shot authorization
  is consumed before streaming. The process must not be restarted.
- `fetch_export.py` requests an ephemeral GitHub identity in memory and
  retrieves ciphertext over HTTPS from a Railway hostname. It does not
  follow redirects, prints no token or database content, validates framing
  and enforces a configured byte limit. It uploads only ciphertext.
- `.github/workflows/original-export-preflight.yml` exercises synthetic
  encryption and authorization and verifies a real, ephemeral GitHub OIDC
  identity. It does not access Railway or production data.
- `.github/workflows/original-export.yml` runs only when a new
  `tools/original_export/export-request.json` is pushed on this diagnostic
  branch. This request file is intentionally absent.

## Requirements before any live operation

1. Verify the remaining portion of the user's $1 authorization, including
   prior Railway usage and billing delay. Verify that the Railway hard limit
   permits the operation without increasing it. Verify GitHub artifact storage
   allowance and any transfer or compute costs as well. Stop if any amount
   cannot be established. Artifact storage may be billed. Do not assume that
   public runner compute being free makes artifact storage free.
2. Confirm that no trading process or other writer is running, the original
   volume is intact, and the actual source path is `/app/data/kalshi.db`.
   Confirm a consistent frozen source. Do not change or replace the volume.
3. Arrange recipient-controlled private-key custody before starting. Generate
   a fresh RSA key in the recipient's protected environment. Only the public
   PEM is sent to Railway, as `ORIGINAL_EXPORT_PUBLIC_KEY_B64`. Never put
   the private key, authentication tokens, or database in GitHub or
   Railway variables, logs, or commits. The private key is required to
   verify and decrypt the result.
4. Review the exact source and prepare a nonsecret request file on this
   diagnostic branch with `url` set to the authorized Railway HTTPS
   `/export` endpoint, `max_bytes` set to the verified upper bound, and
   `budget_verified` set to true only after the cost checks above.
   The flag is an operator assertion, not an automatic billing check.
   A push of that file starts the GitHub job. The job waits briefly for
   `/health` before requesting its identity. Do not create the request
   or start a deployment until the retrieval method and budget are verified.
5. Bind an export-only service to the original frozen volume with no other
   writers, no trading code, one replica and restart policy NEVER. Build
   using this directory as the root, not the repository root. Set
   `ORIGINAL_EXPORT_ENABLED=1`, `ORIGINAL_EXPORT_RUN_ID` to the new
   GitHub run ID, `ORIGINAL_EXPORT_SHA` to its exact commit SHA, and
   `ORIGINAL_EXPORT_PUBLIC_KEY_B64` to the recipient's public PEM encoded
   in base64. These values are nonsecret. The server checks the repository
   ID, workflow path, branch, run ID, first attempt, SHA, issuer and
   audience. No Railway token is given to GitHub.
6. As soon as the encrypted transfer completes, stop the Railway deployment
   and verify it is offline. Remove the temporary endpoint and configuration
   when safe, preserve the original volume, and invalidate any temporary
   access. The consumed one-shot authorization is effective for the lifetime
   of that process. GitHub-issued OIDC tokens expire at the issuer and are
   discarded from memory. Never persist them. If a Railway token was used
   for administration, revoke it immediately.
7. Download the encrypted artifact privately and verify its authenticated
   final frame and manifest with `secure_export.py verify`, supplying the
   private key through a separate file descriptor. Only then decrypt to
   protected temporary storage, check SQLite integrity including WAL, and
   audit completeness before chronological offline retraining. Do not log
   account records. Remove the artifact promptly when no longer needed,
   subject to the verified storage budget.

The workflow checks stream structure only. Cryptographic verification by the
recipient and source-history reconciliation remain mandatory. A valid archive
alone cannot prove that the source contains all historical records.
