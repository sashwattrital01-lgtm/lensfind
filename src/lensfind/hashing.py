"""Deterministic cryptographic hashing, perceptual dHash, and canonical JSON helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hexadecimal SHA-256 digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Return lowercase hexadecimal SHA-256 digest of a file read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_dhash(image: Image.Image, hash_size: int = 8) -> str:
    """Compute a 64-bit difference hash (dHash) as a 16-char lowercase hex string."""
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    hex_len = (hash_size * hash_size + 3) // 4
    return f"{value:0{hex_len}x}"


def hamming_distance_hex(h1: str, h2: str) -> int:
    """Compute Hamming distance between two equal-length hexadecimal hashes."""
    if len(h1) != len(h2):
        raise ValueError(f"Hash length mismatch: {len(h1)} != {len(h2)}")
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize payload to deterministic UTF-8 JSON bytes with LF newlines."""
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    return text.encode("utf-8")


def write_json_deterministic(path: Path, payload: Any) -> str:
    """Write deterministic JSON with LF newlines and return its SHA-256 digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = canonical_json_bytes(payload)
    path.write_bytes(raw)
    return sha256_bytes(raw)


def read_json(path: Path) -> Any:
    """Read UTF-8 JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))
