"""Unit tests for safe in-memory image decoding, color summaries, and feature extractors."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from lensfind.config import MODEL_CARD_PATH, MODELS_DIR
from lensfind.features import (
    CorruptImageError,
    OnnxVisualEmbedder,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
    decode_image_bytes,
    extract_color_hist,
    extract_color_summary,
    extract_color_texture,
    palette_distance,
)
from lensfind.hashing import read_json
from lensfind.schemas import ModelCard


def _make_image_bytes(
    fmt: str = "PNG",
    size: tuple[int, int] = (96, 64),
    mode: str = "RGB",
    color: tuple[int, ...] = (40, 110, 190),
) -> bytes:
    img = Image.new(mode, size, color)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_decode_valid_formats_and_rgba_grayscale(fmt: str) -> None:
    raw = _make_image_bytes(fmt=fmt)
    rgb, info = decode_image_bytes(raw)
    assert rgb.mode == "RGB"
    assert info.format == fmt
    assert info.width == 96
    assert info.height == 64
    assert info.byte_length == len(raw)

    rgba_raw = _make_image_bytes(fmt="PNG", mode="RGBA", color=(20, 80, 160, 128))
    rgb2, _ = decode_image_bytes(rgba_raw)
    assert rgb2.mode == "RGB"

    gray_raw = _make_image_bytes(fmt="PNG", mode="L", color=(120,))
    rgb3, _ = decode_image_bytes(gray_raw)
    assert rgb3.mode == "RGB"


def test_decode_rejects_svg_gif_empty_corrupt_oversize_tiny() -> None:
    svg = b'<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64"></svg>'
    with pytest.raises(UnsupportedMediaTypeError):
        decode_image_bytes(svg)

    gif_raw = _make_image_bytes(fmt="GIF")
    with pytest.raises(UnsupportedMediaTypeError):
        decode_image_bytes(gif_raw)

    with pytest.raises(CorruptImageError):
        decode_image_bytes(b"")

    # Truncated PNG header
    with pytest.raises(CorruptImageError):
        decode_image_bytes(b"\x89PNG\r\n\x1a\n" + b"broken-bytes-1234")

    # Tiny dimensions below minimum
    tiny = _make_image_bytes(fmt="PNG", size=(8, 8))
    with pytest.raises(CorruptImageError):
        decode_image_bytes(tiny)

    # Exceeds byte cap
    raw = _make_image_bytes(fmt="PNG", size=(64, 64))
    with pytest.raises(PayloadTooLargeError):
        decode_image_bytes(raw, max_bytes=len(raw) - 1)


def test_classical_descriptors_deterministic_and_unit_norm() -> None:
    img = Image.new("RGB", (128, 96), (30, 120, 200))
    h1 = extract_color_hist(img)
    h2 = extract_color_hist(img)
    assert h1.shape == (256,)
    assert np.allclose(h1, h2)
    assert np.linalg.norm(h1) == pytest.approx(1.0, abs=1e-5)

    t1 = extract_color_texture(img)
    t2 = extract_color_texture(img)
    assert t1.shape == (448,)
    assert np.allclose(t1, t2)
    assert np.linalg.norm(t1) == pytest.approx(1.0, abs=1e-5)


def test_color_summary_and_palette_distance() -> None:
    blue = Image.new("RGB", (64, 64), (20, 50, 210))
    red = Image.new("RGB", (64, 64), (210, 40, 30))
    _, _, sb = extract_color_summary(blue, n_colors=3)
    _, _, sr = extract_color_summary(red, n_colors=3)
    assert palette_distance(sb, sb) == pytest.approx(0.0)
    assert palette_distance(sb, sr) > 0.4


def test_onnx_embedder_deterministic_and_unit_norm() -> None:
    card = ModelCard.model_validate(read_json(MODEL_CARD_PATH))
    embedder = OnnxVisualEmbedder(MODELS_DIR / card.onnx_filename, card)
    img = Image.new("RGB", (180, 120), (140, 90, 50))
    v1 = embedder.embed(img)
    v2 = embedder.embed(img)
    assert v1.shape == (card.embedding_dim,)
    assert np.all(np.isfinite(v1))
    assert np.linalg.norm(v1) == pytest.approx(1.0, abs=1e-5)
    assert np.allclose(v1, v2, atol=1e-6)
