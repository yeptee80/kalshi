"""Stream a frozen Original SQLite database into an authenticated encrypted archive.

Never writes plaintext. Run encrypt in an export-only process with no trading code.
Decrypt/verify take the private key from a separate file descriptor, never an argument.
"""
import argparse
import hashlib
import io
import json
import os
import stat
import struct
import sys
import tarfile
import tempfile
from pathlib import Path

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

MAGIC = b"OKDBX001"
LABEL = b"original-sqlite-export-v1"
CHUNK = 1024 * 1024
NAMES = ("kalshi.db", "kalshi.db-wal", "kalshi.db-journal")
MANIFEST = "manifest.json"


def exact(stream, n):
    parts = bytearray()
    while len(parts) < n:
        block = stream.read(n - len(parts))
        if not block:
            raise ValueError("truncated encrypted stream")
        parts.extend(block)
    return bytes(parts)


def oaep():
    return padding.OAEP(mgf=padding.MGF1(hashes.SHA256()),
                        algorithm=hashes.SHA256(), label=LABEL)


def check_rsa(key):
    if not isinstance(key, (rsa.RSAPublicKey, rsa.RSAPrivateKey)) or not 3072 <= key.key_size <= 8192:
        raise ValueError("RSA key must be 3072–8192 bits")


class EncryptWriter:
    def __init__(self, output, public_key):
        check_rsa(public_key)
        self.output = output
        # Retain the data key only long enough to wrap it.
        key = os.urandom(32)
        self.aes = AESGCM(key)
        wrapped = public_key.encrypt(key, oaep())
        del key
        self.prefix = os.urandom(8)
        self.header = MAGIC + struct.pack(">H", len(wrapped)) + wrapped + self.prefix
        output.write(self.header)
        self.buffer = bytearray()
        self.index = 0

    def frame(self, data, final=False):
        if self.index >= 2**32:
            raise ValueError("stream too long")
        flag = int(final)
        meta = struct.pack(">BI", flag, len(data))
        counter = struct.pack(">I", self.index)
        aad = self.header + counter + meta
        cipher = self.aes.encrypt(self.prefix + counter, bytes(data), aad)
        self.output.write(meta + cipher)
        self.index += 1

    def write(self, data):
        size = len(data)
        self.buffer.extend(data)
        while len(self.buffer) >= CHUNK:
            self.frame(self.buffer[:CHUNK])
            del self.buffer[:CHUNK]
        return size

    def finish(self):
        if self.buffer:
            self.frame(self.buffer)
            self.buffer.clear()
        self.frame(b"", final=True)
        self.output.flush()


def decrypt_blocks(source, private_key):
    check_rsa(private_key)
    if exact(source, len(MAGIC)) != MAGIC:
        raise ValueError("invalid export header")
    length_bytes = exact(source, 2)
    length = struct.unpack(">H", length_bytes)[0]
    if length != private_key.key_size // 8:
        raise ValueError("invalid wrapped key length")
    wrapped = exact(source, length)
    prefix = exact(source, 8)
    header = MAGIC + length_bytes + wrapped + prefix
    aes = AESGCM(private_key.decrypt(wrapped, oaep()))
    index = 0
    while index < 2**32:
        meta = exact(source, 5)
        flag, size = struct.unpack(">BI", meta)
        if flag not in (0, 1) or size > CHUNK or (flag == 0 and size == 0) or (flag == 1 and size != 0):
            raise ValueError("invalid encrypted frame")
        counter = struct.pack(">I", index)
        plain = aes.decrypt(prefix + counter, exact(source, size + 16), header + counter + meta)
        index += 1
        if flag:
            if source.read(1):
                raise ValueError("unexpected trailing bytes")
            return
        yield plain
    raise ValueError("stream too long")


def snapshot(directory):
    result = {}
    for name in NAMES:
        path = directory / name
        try:
            st = path.lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("database inputs must be regular files")
        result[name] = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
    if NAMES[0] not in result:
        raise ValueError("database missing")
    return result


class HashReader:
    def __init__(self, source):
        self.source = source
        self.digest = hashlib.sha256()

    def read(self, size=-1):
        data = self.source.read(size)
        self.digest.update(data)
        return data


def export(directory, output, public_key):
    before = snapshot(directory)
    writer = EncryptWriter(output, public_key)
    manifest = {}
    with tarfile.open(fileobj=writer, mode="w|", format=tarfile.USTAR_FORMAT) as archive:
        for name, identity in before.items():
            fd = os.open(directory / name, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            with os.fdopen(fd, "rb") as source:
                st = os.fstat(source.fileno())
                if (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns) != identity:
                    raise ValueError("database changed before reading")
                reader = HashReader(source)
                info = tarfile.TarInfo(name)
                info.size, info.mode = st.st_size, 0o600
                archive.addfile(info, reader)
                manifest[name] = {"bytes": st.st_size, "sha256": reader.digest.hexdigest()}
        raw = json.dumps({"version": 1, "files": manifest}, sort_keys=True).encode()
        info = tarfile.TarInfo(MANIFEST)
        info.size, info.mode = len(raw), 0o600
        archive.addfile(info, io.BytesIO(raw))
    if snapshot(directory) != before:
        raise ValueError("database changed during export")
    writer.finish()


class BlockReader(io.RawIOBase):
    def __init__(self, blocks):
        self.blocks = iter(blocks)
        self.pending = bytearray()

    def readable(self):
        return True

    def readinto(self, target):
        while not self.pending:
            try:
                self.pending.extend(next(self.blocks))
            except StopIteration:
                return 0
        n = min(len(target), len(self.pending))
        target[:n] = self.pending[:n]
        del self.pending[:n]
        return n


def verify(source, private_key):
    stream = io.BufferedReader(BlockReader(decrypt_blocks(source, private_key)))
    actual, manifest = {}, None
    with tarfile.open(fileobj=stream, mode="r|") as archive:
        for member in archive:
            if not member.isfile():
                raise ValueError("unexpected archive entry")
            f = archive.extractfile(member)
            if member.name == MANIFEST:
                if manifest is not None or member.size > 65536:
                    raise ValueError("invalid manifest")
                manifest = json.loads(f.read())
            elif member.name in NAMES and member.name not in actual and manifest is None:
                reader = HashReader(f)
                while reader.read(CHUNK):
                    pass
                actual[member.name] = {"bytes": member.size, "sha256": reader.digest.hexdigest()}
            else:
                raise ValueError("unexpected archive entry")
    # Drain beyond tar EOF so the final authentication frame is checked.
    while stream.read(CHUNK):
        pass
    if NAMES[0] not in actual or manifest != {"version": 1, "files": actual}:
        raise ValueError("manifest mismatch")


def self_test():
    from cryptography.exceptions import InvalidTag
    key = rsa.generate_private_key(public_exponent=65537, key_size=3072)
    with tempfile.TemporaryDirectory() as directory:
        p = Path(directory)
        (p / NAMES[0]).write_bytes(b"synthetic database " * 90000)
        (p / NAMES[1]).write_bytes(b"synthetic wal")
        output = io.BytesIO()
        export(p, output, key.public_key())
        data = output.getvalue()
        verify(io.BytesIO(data), key)
        for bad in (data[:-1], data[:100], data + b"x", data[:-32] + bytes([data[-32] ^ 1]) + data[-31:]):
            try:
                verify(io.BytesIO(bad), key)
            except (ValueError, InvalidTag, tarfile.TarError, EOFError):
                continue
            raise AssertionError("corrupt stream accepted")


def main():
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="command", required=True)
    enc = subs.add_parser("encrypt")
    enc.add_argument("--directory", type=Path, required=True)
    enc.add_argument("--public-key", type=Path, required=True)
    for command in ("verify", "decrypt"):
        sub = subs.add_parser(command)
        sub.add_argument("--private-key-fd", type=int, required=True)
    subs.add_parser("self-test")
    args = parser.parse_args()
    if args.command == "self-test":
        self_test()
        print("Synthetic encryption and tamper checks passed.")
    elif args.command == "encrypt":
        key = serialization.load_pem_public_key(args.public_key.read_bytes())
        export(args.directory, sys.stdout.buffer, key)
    else:
        with os.fdopen(os.dup(args.private_key_fd), "rb") as keyfile:
            key = serialization.load_pem_private_key(keyfile.read(), password=None)
        if args.command == "verify":
            verify(sys.stdin.buffer, key)
            print("Encrypted archive verified.", file=sys.stderr)
        else:
            for block in decrypt_blocks(sys.stdin.buffer, key):
                sys.stdout.buffer.write(block)
            sys.stdout.buffer.flush()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Avoid logging paths, key material, database contents, or exception text.
        print("Export operation failed: " + type(exc).__name__, file=sys.stderr)
        sys.exit(1)
