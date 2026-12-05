"""One SHA-256 of a file."""
from hashlib import file_digest


def sha256(path):
    with open(path, "rb") as f:
        return file_digest(f, "sha256").hexdigest()
