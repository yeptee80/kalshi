"""Synthetic end-to-end checks. No production data or credentials."""
import http.client
import io
import tempfile
import threading
import time
from http.server import HTTPServer
from pathlib import Path

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa

from export_oidc import AUDIENCE, ISSUER, authorize, export_expectations
from export_server import handler_factory
from secure_export import verify
from fetch_export import copy_encrypted, endpoint


def main():
    signing = rsa.generate_private_key(public_exponent=65537, key_size=3072)
    recipient = rsa.generate_private_key(public_exponent=65537, key_size=3072)
    expected = export_expectations("123456", "a" * 40)
    now = int(time.time())
    claims = dict(expected, iss=ISSUER, aud=AUDIENCE, iat=now, nbf=now - 1, exp=now + 300)
    token = jwt.encode(claims, signing, algorithm="RS256")
    key = lambda _: signing.public_key()
    authorize(token, key, expected)
    for field in ("repository", "repository_id", "ref", "workflow_ref", "event_name",
                  "run_id", "run_attempt", "sha", "runner_environment", "aud", "iss"):
        bad = jwt.encode(dict(claims, **{field: "wrong"}), signing, algorithm="RS256")
        try:
            authorize(bad, key, expected)
        except (ValueError, jwt.PyJWTError):
            continue
        raise AssertionError("incorrect claim accepted")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)
        (path / "kalshi.db").write_bytes(b"synthetic only" * 10000)
        server = HTTPServer(("127.0.0.1", 0),
                            handler_factory(expected, recipient.public_key(), path, key))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            def request(bearer):
                conn = http.client.HTTPConnection(*server.server_address, timeout=15)
                conn.request("POST", "/export", body=b"",
                             headers={"Authorization": "Bearer " + bearer})
                response = conn.getresponse()
                status, body = response.status, response.read()
                conn.close()
                return status, body
            assert request("invalid")[0] == 401
            status, body = request(token)
            assert status == 200 and b"synthetic only" not in body
            verify(io.BytesIO(body), recipient)
            downloaded = io.BytesIO()
            copy_encrypted(io.BytesIO(body), downloaded, len(body))
            verify(io.BytesIO(downloaded.getvalue()), recipient)
            for stream, limit in ((body[:-1], len(body)), (body + b"x", len(body) + 1),
                                  (body, len(body) - 1)):
                try:
                    copy_encrypted(io.BytesIO(stream), io.BytesIO(), limit)
                except (ValueError, OSError):
                    continue
                raise AssertionError("invalid transfer accepted")
            assert endpoint("https://example-production.up.railway.app/export")
            for url in ("http://example.up.railway.app/export",
                        "https://example.up.railway.app.evil.test/export",
                        "https://example.up.railway.app/export?token=secret"):
                try:
                    endpoint(url)
                except ValueError:
                    continue
                raise AssertionError("invalid endpoint accepted")
            assert request(token)[0] == 409
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
    print("Synthetic HTTP handler authorization, encryption and replay checks passed.")


if __name__ == "__main__":
    main()
