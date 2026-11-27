"""Read and write experiment tables and hash input files for provenance."""

import csv
import hashlib
from pathlib import Path


def read_csv(path, *, encoding="utf-8"):
    with Path(path).open(newline="", encoding=encoding) as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, *, fieldnames=None, encoding="utf-8"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding=encoding) as stream:
        if fieldnames is None:
            if not rows:
                return
            fieldnames = list(rows[0])
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()
