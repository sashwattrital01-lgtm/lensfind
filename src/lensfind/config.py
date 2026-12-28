"""Repository-relative paths and immutable configuration constants for LensFind."""

from __future__ import annotations

from pathlib import Path

PACKAGE_VERSION = "0.1.0"
SCHEMA_VERSION = "1.0.0"

# Source-tree layout: src/lensfind/config.py -> repo root is parents[2]
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
GALLERY_DIR = DATA_DIR / "gallery"
THUMBS_DIR = GALLERY_DIR / "thumbs"
MANIFEST_PATH = GALLERY_DIR / "manifest.json"
ATTRIBUTION_CSV_PATH = GALLERY_DIR / "attribution.csv"
CURATED_IDS_PATH = GALLERY_DIR / "curated_ids.json"

ARTIFACTS_DIR = REPO_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
MODEL_CARD_PATH = MODELS_DIR / "model_card.json"
EDA_PATH = ARTIFACTS_DIR / "eda.json"
EVALUATION_PATH = ARTIFACTS_DIR / "evaluation.json"
EMBEDDINGS_PATH = ARTIFACTS_DIR / "embeddings.npz"
INDEX_META_PATH = ARTIFACTS_DIR / "index_meta.json"

# Ingestion and thumbnail parameters
MET_API_BASE = "https://collectionapi.metmuseum.org/public/collection"
MET_SEARCH_URL = f"{MET_API_BASE}/v1.1/search"
MET_OBJECT_URL = f"{MET_API_BASE}/v1/objects"
SOURCE_NAME = "The Metropolitan Museum of Art Open Access"
LICENSE_NAME = "CC0 1.0"
LICENSE_URL = "https://creativecommons.org/publicdomain/zero/1.0/"

THUMB_MAX_SIDE = 320
THUMB_WEBP_QUALITY = 82
SPLIT_SEED = 42
NEAR_DUP_DHASH_THRESHOLD = 6

# Retrieval & model identifiers
DEFAULT_MODEL = "neural"
MODEL_ALIASES: dict[str, str] = {
    "neural": "neural",
    "color_hist": "color_hist",
    "color_texture": "color_texture",
}
MODEL_LABELS: dict[str, str] = {
    "neural": "MobileNetV3-Large visual embedding (ONNX FP16)",
    "color_texture": "HSV+RGB spatial color + gradient orientation descriptor",
    "color_hist": "HSV+RGB global color histogram baseline",
}

DEFAULT_K = 10
MIN_K = 1
MAX_K = 50
EVAL_KS: tuple[int, ...] = (1, 5, 10, 20)
BOOTSTRAP_ITERS = 2000
BOOTSTRAP_SEED = 2026

# Bounded in-memory upload safety limits
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MiB
UPLOAD_CHUNK_BYTES = 64 * 1024
MAX_IMAGE_PIXELS = 16_000_000
MAX_IMAGE_SIDE = 8192
MIN_IMAGE_SIDE = 16
ALLOWED_IMAGE_FORMATS: frozenset[str] = frozenset({"JPEG", "PNG", "WEBP"})
ALLOWED_CONTENT_TYPES: frozenset[str] = frozenset(
    {"image/jpeg", "image/jpg", "image/png", "image/webp"}
)

# Canonical semantic class metadata
CLASS_ORDER: tuple[str, ...] = (
    "ceramics",
    "botanical",
    "landscape",
    "textiles",
    "timepieces",
    "instruments",
)
CLASS_DESCRIPTIONS: dict[str, str] = {
    "ceramics": "Nonfigurative ceramic and porcelain vessels (vases, jars, bowls, teapots).",
    "botanical": "Botanical studies, herbarium sheets, and floral/plant works on paper.",
    "landscape": "Pure landscape paintings, watercolors, and prints without figurative focus.",
    "textiles": "Woven silk, velvet, brocade, damask, carpet, and embroidered textile panels.",
    "timepieces": "Antique pocket watches, mantel clocks, and table clocks.",
    "instruments": "Acoustic musical instruments (violins, guitars, lutes, flutes, harps).",
}
