# Original database export preparation

This is an unactivated export component. It contains no trading code, credentials,
or production data. It does not provision infrastructure or retrieve data by itself.

## What it does

`secure_export.py encrypt` streams the frozen `kalshi.db` and any accompanying
`kalshi.db-wal` and `kalshi.db-journal` into a tar stream encrypted with
AES-256-GCM. The per-export key is wrapped to an RSA public key of 3072 bits or
more with OAEP-SHA256. A final authenticated frame detects truncation. An
encrypted manifest records the byte sizes and SHA-256 hashes of the inputs.
The script reads the source files without opening SQLite or modifying them.
It aborts without a final frame if file identity, size, or modification time
changes during the read. The source must be quiescent throughout. These
checks do not replace a consistent snapshot or prove that every historical
record still exists.

Only the public key belongs on the exporter. The private decryption key must
remain under the recipient's control, outside GitHub and Railway. The verify
and decrypt commands read its unencrypted PEM from a separate file descriptor
so it need not be placed in an argument or environment variable. The script
never writes plaintext files. Decryption emits a tar stream to stdout. Verify
the entire encrypted stream first, then decrypt from the same unchanged file.
Treat the plaintext as sensitive. For offline training use a protected
RAM-backed workspace or encrypted local storage and check SQLite integrity,
including any WAL, before consuming data.

## Preconditions for a live export

1. Confirm the remaining portion of the user's $1 authorization, including
   prior usage. Railway's workspace hard limit must allow the operation.
   Do not raise it. Account for storage, compute and transfer, and allow for
   billing delay. Stop if the budget cannot be verified.
2. Establish an authorized, short-lived, least-privilege SSH transport. No
   credential has been provisioned here. GitHub's public repository has no
   configured Actions secrets. Do not put a credential, database, or private
   key in a commit, workflow input, log, or artifact.
3. Only after the retrieval method and budget are verified, run an export-only
   container with the original volume attached, no trading code, no public
   domain, no automatic restarts, and no other writers. Confirm the actual
   start command and mount before starting. The Dockerfile is a minimal
   holding image; it is not an instruction to deploy it.
4. Through the authenticated SSH transport, stream the exporter output to the
   recipient. For example, run `python /app/secure_export.py encrypt
   --directory /app/data --public-key /path/to/recipient-public.pem` remotely.
   Redirect binary stdout to an encrypted file on the receiving side.
   Never use a pseudo-terminal. Check the remote exit status and verify the
   full stream with `verify`. Never print or upload plaintext.
5. Stop the temporary Railway deployment immediately after transfer, revoke
   temporary access, and verify the service is offline. Retain the original
   volume. Only then decrypt in protected storage and audit/retrain offline.

The Actions workflow runs synthetic encryption and tamper checks only. It
does not test Railway authentication or retrieve the production database.
