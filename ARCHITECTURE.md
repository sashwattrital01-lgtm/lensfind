# LensFind architecture

LensFind separates **one-time cached curation & model export** from **deterministic offline artifact generation** and **read-only offline serving**. Serving and clean-clone tests never access the network and never retain user-uploaded data.

## Implemented Data Flow

```text
[One-time, cached, gitignored]
The Met Collection API (/v1.1/search + /v1/objects)
        │  scripts/curate_met.py fetch  (polite rate limits, cookie session)
        ▼
  data/raw/{search_pools.json, meta/*.json, images/*.jpg, sheets/*.jpg}
        │  Manual visual review of contact sheets -> data/gallery/curated_ids.json
        │  scripts/curate_met.py finalize --query-per-class 7
        ▼
  data/gallery/{manifest.json, attribution.csv, thumbs/*.webp}   [COMMITTED, 1.86 MiB]

[One-time isolated export, no PyTorch in uv.lock]
torchvision MobileNetV3-Large (IMAGENET1K_V2, see THIRD_PARTY_NOTICES.md)
        │  scripts/export_backbone.py --arch mobilenet_v3_large --precision fp16
        ▼
  artifacts/models/{mobilenet_v3_large_emb_fp16.onnx, model_card.json} [5.69 MiB]

[Deterministic offline build]
  data/gallery/* + artifacts/models/*
        │  scripts/build_artifacts.py
        ▼
  artifacts/{embeddings.npz, eda.json, evaluation.json, index_meta.json}
        │  (uncompressed deterministic ZipInfo timestamps + canonical LF JSON + SHA-256 chain)
        ▼
  LensFindStore.load()  ── cryptographic verification on startup
        │
        ▼
  FastAPI lensfind.service:app  (read-only offline serving + in-memory upload search)
```

## Module Responsibilities

| Module | Role |
| --- | --- |
| `src/lensfind/config.py` | Repo-relative paths, canonical class order, upload caps, model identifiers/labels. |
| `src/lensfind/hashing.py` | Chunked SHA-256, 64-bit dHash, Hamming distance, canonical LF JSON writer. |
| `src/lensfind/schemas.py` | Strict Pydantic v2 models (`extra="forbid"`) for manifests, model cards, index metadata, and API payloads. |
| `src/lensfind/ingestion.py` | Offline verifier for `manifest.json`, CC0 flags, thumbnail existence/size/SHA-256/decode, path-escape guards, uniqueness, and cross-split dHash leakage checks. |
| `src/lensfind/features.py` | Safe in-memory image decoding (magic bytes, Pillow verify/load, decompression-bomb cap, EXIF transpose, RGBA white composite), median-cut dominant palettes, `color_hist` (`256-d`), `color_texture` (`448-d`), and SHA-256-verified CPU `OnnxVisualEmbedder` (`960-d`, single-threaded sequential ORT). |
| `src/lensfind/eda.py` | Cohort distributions, missingness, per-class visual stats, uniqueness, dHash leakage checks, and max cross-split neural cosine audit. |
| `src/lensfind/evaluation.py` | Exact IR metrics (`Recall@K`, `Precision@K`, `Hit@K`, `NDCG@K`, `mAP`, `mAP@10`, `MRR`), exact combinatorial random expectation, paired query-level bootstrap 95% CIs, 5-fold stratified CV, confusion matrices, and qualitative win/loss analysis. |
| `src/lensfind/store.py` | Read-only offline store verifying every SHA-256 link in `index_meta.json`, filtering gallery candidates, ranking via dot product on L2-normalized vectors with deterministic `object_id` tie-breaking, and assembling explainable `ScoreEvidence` + `BaselineComparison` payloads. |
| `src/lensfind/service.py` | Typed FastAPI `app` (`create_app(store=None)` for DI/testing), bounded streaming upload reader, strict error-status mapping, zero disk persistence, opt-in CORS (`LENSFIND_CORS_ORIGINS`), and `nosniff` thumbnail headers. |
| `src/lensfind/cli.py` | `lensfind verify` and `lensfind serve` entry points. |

## Artifact Schemas and Integrity Chain

`artifacts/index_meta.json` anchors the entire offline bundle:
- `run_id`: `lf-` + first 12 hex chars of SHA-256 over the sorted `artifact_sha256` manifest.
- `artifact_sha256`: SHA-256 digests of `manifest.json`, `eda.json`, `evaluation.json`, `embeddings.npz`, `models/model_card.json`, and `models/mobilenet_v3_large_emb_fp16.onnx`.
- `thumbnail_tree_sha256`: aggregate SHA-256 over every sorted `(object_id, thumbnail_path, thumbnail_sha256)` entry in `manifest.json`.
- `embeddings.npz`: stored as uncompressed deterministic `.npy` entries (`object_ids` int64, `splits` U8, `neural` float32 `(144, 960)`, `color_texture` float32 `(144, 448)`, `color_hist` float32 `(144, 256)`), loaded with `allow_pickle=False`.
- `data/gallery/manifest.json`: strict schema enforcing `license == "CC0 1.0"`, `is_public_domain == true`, 64-char `thumbnail_sha256`, 16-char `dhash`, `split` in `{"gallery", "query"}`, and 1–5 hex color swatches.

## Failure Behavior

| Condition | Layer & Behavior |
| --- | --- |
| Missing `index_meta.json`, `eda.json`, `evaluation.json`, `embeddings.npz`, `model_card.json`, `.onnx`, or thumbnail | `LensFindStore.load()` raises `ArtifactIntegrityError` (fails startup / CLI exits `1`; if deferred via request path returns HTTP `503`). |
| Tampered artifact, thumbnail, or ONNX SHA-256 | `ArtifactIntegrityError` naming expected vs actual digest. |
| Corrupt `.npz`, NaN/Inf embeddings, non-unit norms, or ID/split mismatch | `ArtifactIntegrityError` during matrix/alignment validation. |
| Thumbnail path escaping repo root | `ManifestIntegrityError` / `ArtifactIntegrityError`; `/thumbnails/{object_id}` resolves solely via the verified manifest dict (`int` key). |
| Non-CC0 object or cross-split overlap / near-duplicate (`dHash <= 6`) | `ManifestIntegrityError` during verification and `build_artifacts.py`. |
| Upload `> 5 MiB` | Chunked reader aborts immediately without buffering entire body; returns HTTP `413`. |
| Upload format not JPEG/PNG/WEBP (e.g., SVG, GIF, HTML, PDF, format/magic mismatch) | Magic-byte + Pillow format check rejects before decoding; returns HTTP `415`. |
| Empty, corrupt, truncated, `< 16px`, `> 8192px`, or `> 16 MP` image upload | `CorruptImageError` (including `DecompressionBombError`); returns HTTP `400`. |
| Unknown `object_id` | HTTP `404`. |
| Invalid `k`, `limit`, `split`, `model`, `object_id <= 0`, or `century_min > century_max` | HTTP `422`. |

## Privacy & Upload Safety

- `POST /search/upload` reads chunks exclusively into in-memory `bytes` capped at `5 MiB`, verifies magic bytes and Pillow integrity, decodes with `ImageOps.exif_transpose` and RGBA-to-white compositing, embeds in CPU memory, clears buffer references in `finally`, and closes the `PIL.Image` and `UploadFile`.
- Client filenames are neither persisted, logged, nor echoed back in responses.
- No upload directories or temporary files are created; `query.persisted` is always `false`.

## Test Gates

1. `tests/test_ingestion_verify.py`: verifies manifest schema, CC0 flags, attribution CSV row count, disjoint split, thumbnail decoding, dimensions, and SHA-256s.
2. `tests/test_features.py`: verifies JPEG/PNG/WEBP/RGBA/grayscale decoding, SVG/GIF/empty/corrupt/tiny/oversize rejection, determinism & unit norms of `color_hist`, `color_texture`, and `OnnxVisualEmbedder`, plus palette distance.
3. `tests/test_evaluation.py`: proves exact hand-calculated IR metrics, checks analytical random baseline against 4,000-trial Monte Carlo, verifies leakage rejection, paired bootstrap CI, and deterministic stratified k-fold CV.
4. `tests/test_store_integrity.py`: verifies clean load and explicit `ArtifactIntegrityError` on missing `index_meta.json`, tampered `embeddings.npz`, tampered thumbnail, and tampered `.onnx`.
5. `tests/test_service.py`: tests every FastAPI route, OpenAPI absence of `/ingest`, `nosniff` WebP serving, disjoint sample search, gallery self-exclusion, filters, validation `422`s, upload `200`/`400`/`413`/`415`, zero filename echo, and zero files created on disk.

Run offline gates: `uv sync --offline --frozen && uv run --offline lensfind verify && uv run --offline pytest -v && uv run --offline ruff check .`.

## Client & Distribution Boundary

The web frontend, visual design, screenshot capture, CI workflows, containerization, and public release belong to the lead after acceptance of `feat/analytics`. Frontend consumers should call `GET /meta` once at boot for class lists, filter facets, model IDs, model card, and upload limits, and display `item.attribution` + `item.object_url` alongside every thumbnail.

## Product runtime

The production entry point serve.py mounts the Vite build after the API routes. The client cancels outdated requests, shows failures with a retry action and derives its downloadable tables from the response. Browser tests use a temporary loopback service. The container uses a separate Node build stage and runs the Python application as a non-root user.
