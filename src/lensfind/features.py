"""Safe in-memory image decoding, color summaries, classical descriptors, and ONNX embeddings."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import (
    ALLOWED_IMAGE_FORMATS,
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_SIDE,
    MAX_UPLOAD_BYTES,
    MIN_IMAGE_SIDE,
)
from .hashing import sha256_file
from .schemas import ColorSwatch, ModelCard

# Prevent Pillow decompression bombs globally when this module is imported.
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


class ImageValidationError(ValueError):
    """Base error for invalid or unsafe image payloads."""


class PayloadTooLargeError(ImageValidationError):
    """Raised when an uploaded image exceeds the byte ceiling."""


class UnsupportedMediaTypeError(ImageValidationError):
    """Raised when bytes are not a permitted JPEG/PNG/WEBP image."""


class CorruptImageError(ImageValidationError):
    """Raised when image bytes fail full decoding or dimension checks."""


@dataclass(frozen=True)
class DecodedImageInfo:
    format: str
    width: int
    height: int
    byte_length: int


def sniff_image_format(data: bytes) -> str | None:
    """Identify permitted raster image formats strictly from magic bytes."""
    if len(data) < 12:
        return None
    if data[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    return None


def _to_clean_rgb(image: Image.Image) -> Image.Image:
    """Apply EXIF orientation and convert to opaque RGB over a white backdrop."""
    transposed = ImageOps.exif_transpose(image)
    if transposed.mode == "RGB":
        return transposed.copy()
    if transposed.mode in ("RGBA", "LA") or (
        transposed.mode == "P" and "transparency" in transposed.info
    ):
        rgba = transposed.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return transposed.convert("RGB")


def decode_image_bytes(
    data: bytes,
    *,
    max_bytes: int = MAX_UPLOAD_BYTES,
    max_pixels: int = MAX_IMAGE_PIXELS,
    max_side: int = MAX_IMAGE_SIDE,
    min_side: int = MIN_IMAGE_SIDE,
) -> tuple[Image.Image, DecodedImageInfo]:
    """Validate and decode image bytes strictly in memory with no disk writes."""
    if len(data) == 0:
        raise CorruptImageError("Image payload is empty.")
    if len(data) > max_bytes:
        raise PayloadTooLargeError(
            f"Image payload ({len(data)} bytes) exceeds limit of {max_bytes} bytes."
        )

    sniffed = sniff_image_format(data)
    if sniffed is None or sniffed not in ALLOWED_IMAGE_FORMATS:
        raise UnsupportedMediaTypeError(
            "Unsupported image format; only JPEG, PNG, and WEBP are accepted."
        )

    try:
        with Image.open(io.BytesIO(data)) as probe:
            fmt = (probe.format or "").upper()
            if fmt not in ALLOWED_IMAGE_FORMATS or fmt != sniffed:
                raise UnsupportedMediaTypeError(
                    f"Image format mismatch or unsupported format: {fmt or 'unknown'}."
                )
            w, h = probe.size
            if w * h > max_pixels:
                raise CorruptImageError(
                    f"Image pixel count ({w * h}) exceeds safety cap of {max_pixels}."
                )
            if max(w, h) > max_side:
                raise CorruptImageError(
                    f"Image dimension ({w}x{h}) exceeds maximum side {max_side}px."
                )
            if min(w, h) < min_side:
                raise CorruptImageError(
                    f"Image dimension ({w}x{h}) is smaller than minimum side {min_side}px."
                )
            probe.verify()
    except ImageValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise CorruptImageError("Image rejected as potential decompression bomb.") from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise CorruptImageError(f"Image failed integrity verification: {exc}") from exc

    try:
        with Image.open(io.BytesIO(data)) as opened:
            opened.load()
            rgb = _to_clean_rgb(opened)
            width, height = rgb.size
            info = DecodedImageInfo(
                format=sniffed,
                width=width,
                height=height,
                byte_length=len(data),
            )
            return rgb, info
    except Image.DecompressionBombError as exc:
        raise CorruptImageError("Image rejected as potential decompression bomb.") from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise CorruptImageError(f"Image failed decoding: {exc}") from exc


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D float32 vector safely."""
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("Cannot L2-normalize zero or non-finite feature vector.")
    return arr / norm


def extract_color_summary(
    image: Image.Image, n_colors: int = 5
) -> tuple[float, float, list[ColorSwatch]]:
    """Compute deterministic mean brightness, mean saturation, and dominant hex swatches."""
    small = image.convert("RGB")
    small.thumbnail((128, 128), Image.Resampling.BILINEAR)

    hsv = np.asarray(small.convert("HSV"), dtype=np.float32) / 255.0
    sat_mean = float(np.mean(hsv[:, :, 1]))
    val_mean = float(np.mean(hsv[:, :, 2]))

    quantized = small.quantize(
        colors=n_colors,
        method=Image.Quantize.MEDIANCUT,
        dither=Image.Dither.NONE,
    )
    palette = quantized.getpalette() or []
    counts = quantized.getcolors(maxcolors=n_colors) or []
    total_px = sum(count for count, _ in counts) or 1
    counts_sorted = sorted(counts, key=lambda pair: (-pair[0], pair[1]))

    swatches: list[ColorSwatch] = []
    for count, idx in counts_sorted[:n_colors]:
        base = idx * 3
        if base + 2 >= len(palette):
            continue
        r, g, b = int(palette[base]), int(palette[base + 1]), int(palette[base + 2])
        swatches.append(
            ColorSwatch(
                hex=f"#{r:02x}{g:02x}{b:02x}",
                rgb=[r, g, b],
                weight=round(count / total_px, 4),
            )
        )
    if not swatches:
        swatches.append(ColorSwatch(hex="#808080", rgb=[128, 128, 128], weight=1.0))
    return round(val_mean, 4), round(sat_mean, 4), swatches


def _joint_hist_3d(arr: np.ndarray, bins: tuple[int, int, int]) -> np.ndarray:
    """Compute an L1-normalized 3D joint histogram over [0, 255] uint8 image channels."""
    bh, bs, bv = bins
    c0 = np.minimum((arr[:, :, 0].astype(np.int32) * bh) // 256, bh - 1)
    c1 = np.minimum((arr[:, :, 1].astype(np.int32) * bs) // 256, bs - 1)
    c2 = np.minimum((arr[:, :, 2].astype(np.int32) * bv) // 256, bv - 1)
    idx = c0 * (bs * bv) + c1 * bv + c2
    hist = np.bincount(idx.ravel(), minlength=bh * bs * bv).astype(np.float32)
    total = float(hist.sum())
    if total > 0.0:
        hist /= total
    return hist


def extract_color_hist(image: Image.Image) -> np.ndarray:
    """Extract 256-d L2-normalized global HSV (12x4x4) + RGB (4x4x4) color histogram baseline."""
    resized = image.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
    rgb = np.asarray(resized, dtype=np.uint8)
    hsv = np.asarray(resized.convert("HSV"), dtype=np.uint8)

    h_hsv = _joint_hist_3d(hsv, (12, 4, 4))  # 192
    h_rgb = _joint_hist_3d(rgb, (4, 4, 4))  # 64
    return l2_normalize(np.concatenate([h_hsv, h_rgb], axis=0))


def _cell_gradient_hist(gray: np.ndarray, grid: int = 4, n_bins: int = 8) -> np.ndarray:
    """Compute unsigned Sobel gradient orientation histograms over a grid x grid spatial layout."""
    g = gray.astype(np.float32) / 255.0
    # Simple Sobel 3x3 kernels via array slicing (no scipy dependency)
    gx = g[:-2, 2:] + 2.0 * g[1:-1, 2:] + g[2:, 2:] - g[:-2, :-2] - 2.0 * g[1:-1, :-2] - g[2:, :-2]
    gy = g[2:, :-2] + 2.0 * g[2:, 1:-1] + g[2:, 2:] - g[:-2, :-2] - 2.0 * g[:-2, 1:-1] - g[:-2, 2:]
    mag = np.sqrt(gx * gx + gy * gy)
    ang = np.mod(np.arctan2(gy, gx), np.pi)  # unsigned [0, pi)
    bin_float = (ang / np.pi) * n_bins
    b0 = np.floor(bin_float).astype(np.int32) % n_bins
    b1 = (b0 + 1) % n_bins
    w1 = bin_float - np.floor(bin_float)
    w0 = 1.0 - w1

    h, w = mag.shape
    ch, cw = h // grid, w // grid
    feats: list[np.ndarray] = []
    for r in range(grid):
        for c in range(grid):
            ys = slice(r * ch, (r + 1) * ch if r < grid - 1 else h)
            xs = slice(c * cw, (c + 1) * cw if c < grid - 1 else w)
            m_cell = mag[ys, xs].ravel()
            hist = np.zeros(n_bins, dtype=np.float32)
            np.add.at(hist, b0[ys, xs].ravel(), m_cell * w0[ys, xs].ravel())
            np.add.at(hist, b1[ys, xs].ravel(), m_cell * w1[ys, xs].ravel())
            feats.append(hist)
    vec = np.concatenate(feats, axis=0)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        vec /= norm
    return vec


def extract_color_texture(image: Image.Image) -> np.ndarray:
    """Extract 448-d spatial HSV color (2x2 grid) + Sobel edge HOG + intensity moments."""
    resized = image.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
    hsv = np.asarray(resized.convert("HSV"), dtype=np.uint8)
    gray = np.asarray(resized.convert("L"), dtype=np.uint8)

    # 2x2 spatial HSV histograms: 4 * (8*3*3) = 288
    color_parts: list[np.ndarray] = []
    for r in range(2):
        for c in range(2):
            patch = hsv[r * 64 : (r + 1) * 64, c * 64 : (c + 1) * 64]
            color_parts.append(_joint_hist_3d(patch, (8, 3, 3)))
    spatial_color = np.concatenate(color_parts, axis=0)
    sc_norm = float(np.linalg.norm(spatial_color))
    if sc_norm > 1e-12:
        spatial_color /= sc_norm

    # 4x4 grid x 8 orientation bins = 128
    grad_hog = _cell_gradient_hist(gray, grid=4, n_bins=8)

    # 4x4 grid intensity mean/std = 32
    gray_f = gray.astype(np.float32) / 255.0
    moments: list[float] = []
    for r in range(4):
        for c in range(4):
            patch_g = gray_f[r * 32 : (r + 1) * 32, c * 32 : (c + 1) * 32]
            moments.append(float(patch_g.mean()))
            moments.append(float(patch_g.std()))
    moment_vec = np.asarray(moments, dtype=np.float32)
    m_norm = float(np.linalg.norm(moment_vec))
    if m_norm > 1e-12:
        moment_vec /= m_norm

    combined = np.concatenate(
        [spatial_color * 1.0, grad_hog * 0.9, moment_vec * 0.4],
        axis=0,
    )
    return l2_normalize(combined)


def palette_distance(swatches_a: list[ColorSwatch], swatches_b: list[ColorSwatch]) -> float:
    """Compute symmetric weighted RGB distance between two color palettes in [0, 1]."""
    if not swatches_a or not swatches_b:
        return 1.0
    max_rgb_dist = float(np.sqrt(3.0 * (255.0**2)))

    def _one_way(src: list[ColorSwatch], dst: list[ColorSwatch]) -> float:
        dst_rgb = np.asarray([s.rgb for s in dst], dtype=np.float32)
        total_w = 0.0
        acc = 0.0
        for s in src:
            s_rgb = np.asarray(s.rgb, dtype=np.float32)
            dists = np.linalg.norm(dst_rgb - s_rgb, axis=1) / max_rgb_dist
            acc += s.weight * float(dists.min())
            total_w += s.weight
        return acc / total_w if total_w > 0.0 else 1.0

    sym = 0.5 * (_one_way(swatches_a, swatches_b) + _one_way(swatches_b, swatches_a))
    return round(float(np.clip(sym, 0.0, 1.0)), 4)


def _pad_to_square_rgb(
    image: Image.Image, fill: tuple[int, int, int] = (245, 243, 239)
) -> Image.Image:
    """Pad an image symmetrically to a square canvas to preserve full silhouettes."""
    w, h = image.size
    if w == h:
        return image
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(image, ((side - w) // 2, (side - h) // 2))
    return canvas


class OnnxVisualEmbedder:
    """Deterministic CPU ONNXRuntime visual embedder verified by SHA-256."""

    def __init__(self, model_path: Path, model_card: ModelCard) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"ONNX backbone file not found: {model_path}")
        actual_sha = sha256_file(model_path)
        if actual_sha != model_card.onnx_sha256:
            raise ValueError(
                f"ONNX backbone SHA-256 mismatch for {model_path.name}: "
                f"expected {model_card.onnx_sha256}, got {actual_sha}"
            )
        self.model_card = model_card
        self.model_path = model_path
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = model_card.input_name
        self._output_name = model_card.output_name
        prep: dict[str, Any] = model_card.preprocessing
        self._image_size = int(prep["image_size"])
        self._mean = np.asarray(prep["mean"], dtype=np.float32).reshape(1, 3, 1, 1)
        self._std = np.asarray(prep["std"], dtype=np.float32).reshape(1, 3, 1, 1)
        self._resize_mode = str(prep.get("resize_mode", "pad_square"))
        fill_raw = prep.get("pad_fill_rgb", [245, 243, 239])
        self._pad_fill = (int(fill_raw[0]), int(fill_raw[1]), int(fill_raw[2]))

    def preprocess(self, image: Image.Image) -> np.ndarray:
        """Convert PIL RGB image into normalized NCHW float32 tensor."""
        rgb = image.convert("RGB")
        if self._resize_mode == "pad_square":
            rgb = _pad_to_square_rgb(rgb, fill=self._pad_fill)
            rgb = rgb.resize((self._image_size, self._image_size), Image.Resampling.BICUBIC)
        elif self._resize_mode == "resize_center_crop":
            resize_short = int(round(self._image_size * 256 / 224))
            w, h = rgb.size
            if w <= h:
                nw, nh = resize_short, int(round(h * resize_short / w))
            else:
                nw, nh = int(round(w * resize_short / h)), resize_short
            rgb = rgb.resize((nw, nh), Image.Resampling.BICUBIC)
            left = (nw - self._image_size) // 2
            top = (nh - self._image_size) // 2
            rgb = rgb.crop((left, top, left + self._image_size, top + self._image_size))
        else:
            rgb = rgb.resize((self._image_size, self._image_size), Image.Resampling.BICUBIC)

        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        nchw = np.transpose(arr, (2, 0, 1))[np.newaxis, :, :, :]
        return (nchw - self._mean) / self._std

    def embed(self, image: Image.Image) -> np.ndarray:
        """Return L2-normalized float32 visual embedding for a single PIL image."""
        tensor = self.preprocess(image)
        outputs = self._session.run([self._output_name], {self._input_name: tensor})
        raw = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        if raw.shape[0] != self.model_card.embedding_dim:
            raise ValueError(
                f"Unexpected embedding dim: expected {self.model_card.embedding_dim}, "
                f"got {raw.shape[0]}"
            )
        return l2_normalize(raw)

    def embed_batch(self, images: list[Image.Image]) -> np.ndarray:
        """Embed a list of PIL images deterministically one-by-one into (N, D) float32."""
        return np.stack([self.embed(img) for img in images], axis=0)
