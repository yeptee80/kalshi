"""GitHub Actions OIDC validation for the export endpoint."""
import json
import threading
import time
import urllib.request

import jwt

ISSUER = "https://token.actions.githubusercontent.com"
JWKS_URL = ISSUER + "/.well-known/jwks"
AUDIENCE = "original-champion-database-export"
REPOSITORY = "yeptee80/kalshi"
REPOSITORY_ID = "1464538736"
BRANCH = "refs/heads/diagnostic/railway-connectivity-dec18"
WORKFLOW = REPOSITORY + "/.github/workflows/original-export.yml@" + BRANCH


class SigningKeys:
    def __init__(self):
        self.keys = {}
        self.expires = 0
        self.lock = threading.Lock()

    def __call__(self, token):
        header = jwt.get_unverified_header(token)
        kid = header.get("kid")
        if header.get("alg") != "RS256" or not isinstance(kid, str) or not 1 <= len(kid) <= 256:
            raise ValueError("invalid signing header")
        with self.lock:
            if time.monotonic() >= self.expires:
                with urllib.request.urlopen(JWKS_URL, timeout=10) as response:
                    raw = response.read(1024 * 1024 + 1)
                if len(raw) > 1024 * 1024:
                    raise ValueError("invalid key set")
                keyset = jwt.PyJWKSet.from_dict(json.loads(raw))
                self.keys = {key.key_id: key.key for key in keyset.keys
                             if key.algorithm_name == "RS256" and key.public_key_use == "sig"}
                self.expires = time.monotonic() + 300
            if kid not in self.keys:
                raise ValueError("unknown signing key")
            return self.keys[kid]


def authorize(token, signing_key, expected):
    if not isinstance(token, str) or len(token) > 16384:
        raise ValueError("invalid token")
    claims = jwt.decode(
        token, signing_key(token), algorithms=["RS256"], audience=AUDIENCE, issuer=ISSUER,
        options={"require": ["exp", "iat", "nbf", "repository", "repository_id",
                             "ref", "event_name", "run_id", "run_attempt",
                             "workflow_ref", "sha", "runner_environment"]},
    )
    if claims["exp"] - claims["iat"] > 900:
        raise ValueError("token lifetime too long")
    if any(str(claims.get(name)) != str(value) for name, value in expected.items()):
        raise ValueError("identity mismatch")
    return claims


def export_expectations(run_id, sha):
    if not str(run_id).isdigit() or len(sha) != 40 or any(c not in "0123456789abcdef" for c in sha):
        raise ValueError("invalid export binding")
    return {"repository": REPOSITORY, "repository_id": REPOSITORY_ID,
            "ref": BRANCH, "workflow_ref": WORKFLOW, "event_name": "push",
            "run_id": str(run_id), "run_attempt": "1", "sha": sha,
            "runner_environment": "github-hosted"}
