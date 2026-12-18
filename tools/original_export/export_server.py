"""Export-only HTTP server for a frozen volume, behind Railway HTTPS."""
import base64
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from secure_export import check_rsa, export
from export_oidc import SigningKeys, authorize, export_expectations


def configuration():
    if os.environ.get("ORIGINAL_EXPORT_ENABLED") != "1":
        raise ValueError("export disabled")
    expected = export_expectations(os.environ["ORIGINAL_EXPORT_RUN_ID"],
                                   os.environ["ORIGINAL_EXPORT_SHA"])
    public = serialization.load_pem_public_key(
        base64.b64decode(os.environ["ORIGINAL_EXPORT_PUBLIC_KEY_B64"], validate=True))
    check_rsa(public)
    return expected, public


def handler_factory(expected, public_key, directory, signing_keys):
    lock = threading.Lock()
    state = {"started": False}

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            self.request.settimeout(15)
            super().setup()

        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/health":
                self.send_response(204)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
            else:
                self.send_error(404)

        def do_POST(self):
            self.connection.settimeout(30)
            if self.path != "/export" or self.headers.get("Content-Length", "0") != "0":
                self.send_error(404)
                return
            auth = self.headers.get("Authorization", "")
            try:
                if not auth.startswith("Bearer "):
                    raise ValueError("missing bearer")
                authorize(auth[7:], signing_keys, expected)
            except Exception:
                self.send_response(401)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return
            with lock:
                if state["started"]:
                    self.send_error(409)
                    return
                state["started"] = True
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                export(directory, self.wfile, public_key)
            except Exception:
                # An incomplete stream cannot pass authenticated final-frame verification.
                pass

    return Handler


def main():
    expected, public = configuration()
    server = HTTPServer(("0.0.0.0", int(os.environ.get("PORT", "8080"))),
                                 handler_factory(expected, public, Path("/app/data"), SigningKeys()))
    server.serve_forever()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        raise SystemExit("Export server unavailable or not explicitly configured.")
