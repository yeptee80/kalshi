"""Retrieve only a structurally complete encrypted export with ephemeral OIDC."""
import json
import os
import re
import struct
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

from export_oidc import AUDIENCE
from secure_export import CHUNK, MAGIC, exact


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def oidc_token():
    url = os.environ["ACTIONS_ID_TOKEN_REQUEST_URL"]
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
        raise ValueError("invalid token endpoint")
    query = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
    query = [(k, v) for k, v in query if k != "audience"] + [("audience", AUDIENCE)]
    url = urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(query)))
    req = urllib.request.Request(url, headers={
        "Authorization": "Bearer " + os.environ["ACTIONS_ID_TOKEN_REQUEST_TOKEN"]})
    with urllib.request.build_opener(NoRedirect).open(req, timeout=15) as response:
        body = response.read(65537)
    if len(body) > 65536:
        raise ValueError("invalid token response")
    return json.loads(body)["value"]


def endpoint(url):
    parts = urllib.parse.urlsplit(url)
    if (parts.scheme != "https" or not parts.hostname
            or not re.fullmatch(r"[a-z0-9][a-z0-9-]*\.up\.railway\.app", parts.hostname)
            or parts.netloc != parts.hostname or parts.path != "/export"
            or parts.query or parts.fragment):
        raise ValueError("invalid Railway HTTPS endpoint")
    return url


def wait_ready(url):
    health = url.removesuffix("/export") + "/health"
    opener = urllib.request.build_opener(NoRedirect)
    for attempt in range(48):
        try:
            with opener.open(health, timeout=10) as response:
                if response.status == 204:
                    return
        except (OSError, ValueError):
            pass
        if attempt < 47:
            time.sleep(5)
    raise TimeoutError("export service unavailable")


def copy_encrypted(response, output, limit):
    count = 0

    def copy(size):
        nonlocal count
        count += size
        if count > limit:
            raise ValueError("export exceeds verified size limit")
        data = exact(response, size)
        output.write(data)
        return data

    if copy(len(MAGIC)) != MAGIC:
        raise ValueError("invalid encrypted stream")
    length = struct.unpack(">H", copy(2))[0]
    if not 384 <= length <= 1024:
        raise ValueError("invalid wrapped key")
    copy(length + 8)
    while True:
        flag, size = struct.unpack(">BI", copy(5))
        if flag not in (0, 1) or size > CHUNK or (flag == 0 and not size) or (flag == 1 and size):
            raise ValueError("invalid frame")
        copy(size + 16)
        if flag:
            if response.read(1):
                raise ValueError("trailing bytes")
            return


def retrieve(url, destination, limit):
    url = endpoint(url)
    if type(limit) is not int or not 1024 <= limit <= 6 * 1024**3:
        raise ValueError("invalid verified size limit")
    wait_ready(url)
    token = oidc_token()
    request = urllib.request.Request(url, data=b"", method="POST",
                                     headers={"Authorization": "Bearer " + token})
    partial = destination.with_suffix(".partial")
    try:
        with urllib.request.build_opener(NoRedirect).open(request, timeout=120) as response:
            if response.status != 200 or response.headers.get_content_type() != "application/octet-stream":
                raise ValueError("unexpected response")
            with partial.open("xb") as output:
                copy_encrypted(response, output, limit)
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)


def main():
    request = json.loads(Path(__file__).with_name("export-request.json").read_text())
    if set(request) != {"url", "max_bytes", "budget_verified"} or request["budget_verified"] is not True:
        raise ValueError("budget verification required")
    retrieve(request["url"], Path(os.environ["RUNNER_TEMP"]) / "original.enc", request["max_bytes"])
    print("Encrypted export received. Recipient must verify its authenticated final frame.")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("Encrypted export failed; no artifact should be published.", file=sys.stderr)
        sys.exit(1)
