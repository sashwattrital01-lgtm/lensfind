# LensFind

Offline content-based image retrieval over a verified CC0 1.0 Metropolitan Museum of Art Open Access collection. Compares pretrained neural visual embeddings (`MobileNetV3-Large` FP16 ONNX, 960-d) against a spatial color+gradient classical descriptor (`448-d`) and a global HSV+RGB color histogram baseline (`256-d`) on strictly disjoint query/gallery splits, exposed through a typed offline FastAPI service (`lensfind.service:app`) with bounded in-memory image uploads and metadata filtering.

## Ownership and acceptance

One writer owns `feat/analytics` (analytical core, curated CC0 offline gallery, compact artifacts, ONNX visual backbone, typed FastAPI service, and offline tests). UI, CI, deployment, publications, and parent Agent Bridge updates belong to the lead after acceptance. No raw downloads (`data/raw/`), credentials, local paths, agent notes, or user uploads are committed to Git.

## Run Identity

| Field | Value |
| --- | --- |
| `run_id` | `lf-e54226945136` |
| `package_version` | `0.1.0` |
| `schema_version` | `1.0.0` |
| `python_version` | `3.11` (locked via `uv.lock`) |
| `split_seed` | `42` (deterministic stratified disjoint split) |
| `bootstrap_iters` / `seed` | `2000` / `2026` |
| `index_meta.json` SHA-256 | `2c3a2629128f30801af2c0ffa4e7d71f062a83169c2b79b4e63c8824bcfcb5e5` |
| `manifest.json` SHA-256 | `3e0453aad9014a3a6bb35d95c01c94587dd18477e5bf907a3b8560b60277e382` |
| `embeddings.npz` SHA-256 | `992f6f017144a0dc2b63d739bb4137949a3eb729683c282a492d320ef7306e7f` |
| `eda.json` SHA-256 | `dd8e80a60204f95db55b58b887fee800249ffe6202d6323618b074e3cdea1f92` |
| `evaluation.json` SHA-256 | `e5b7deaf262fb9782c7d2917ddeec9457c6f01b8f39368822d5e5f3c6802550f` |
| `models/mobilenet_v3_large_emb_fp16.onnx` SHA-256 | `2810e8cd78a24c9c4dc822a078c6dbe61295189d0c4e039d7e1945bc1c01cbc2` |
| `models/model_card.json` SHA-256 | `4204c0c449204e4cbf752621234accd4526d505433d6109947af94aa91e88fc6` |
| `thumbnail_tree_sha256` | `0a8f89c694581b03b101f39f3162f4e77bdb3aa55569201f1c13efef5573375a` |

Re-running `uv run python scripts/build_artifacts.py` reproduces the exact byte-for-byte `index_meta.json` SHA-256 and `run_id`.

## Sources and Reuse Conditions

1. **Curated Gallery Images & Metadata:**
   - **Source:** The Metropolitan Museum of Art Collection API (`https://collectionapi.metmuseum.org/public/collection`; search via `/v1.1/search`, since `/v1/search` was retired on 2026-10-01; object records via `/v1/objects/{objectID}`).
   - **License:** Creative Commons Zero 1.0 Universal (**CC0 1.0**), https://creativecommons.org/publicdomain/zero/1.0/.
   - **Verification:** Every object in `data/gallery/manifest.json` was verified to have `isPublicDomain: true` and `primaryImageSmall` served from `https://images.metmuseum.org/`.
   - **Attribution:** Although CC0 waives legal attribution requirements, full object-level attribution strings, credit lines, dates, artists, and canonical `objectURL` links are retained in `data/gallery/manifest.json` and `data/gallery/attribution.csv`.
   - **Screening:** Automated tag/title filters excluded figurative, portrait, nude, religious, military, weapon, funerary, and sensitive terms. Every candidate was then visually reviewed via contact sheets (`data/raw/sheets/*.jpg`, gitignored) to remove archival B&W scans, color calibration strips, drawings misclassified as 3D objects, torn fragments, companion-set near-duplicates, and any object with human figures or sensitive content.

2. **Pretrained Visual Embedding Backbone:**
   - **Model:** torchvision `MobileNetV3-Large` (`MobileNet_V3_Large_Weights.IMAGENET1K_V2`), convolutional trunk through global average pooling (`960-d` embedding; ImageNet 1000-class head removed).
   - **torchvision software license** (see THIRD_PARTY_NOTICES.md for the pretrained model) — **BSD-3-Clause** (https://github.com/pytorch/vision/blob/main/LICENSE).
   - **Export & Size:** Exported once via isolated `scripts/export_backbone.py` to `artifacts/models/mobilenet_v3_large_emb_fp16.onnx` (`5.69 MiB` / `5,969,532` bytes; FP32 I/O, FP16 internal weights; parity cosine `0.999977` vs PyTorch FP32 reference). Zero PyTorch dependency in `uv.lock`.

3. **Runtime Dependencies:** Locked in `uv.lock` (`fastapi`, `uvicorn`, `pydantic`, `numpy`, `pillow`, `onnxruntime`, `python-multipart`, `requests`; dev group: `httpx`, `pytest`, `ruff`). See `THIRD_PARTY_NOTICES.md`.

## Cohort, Units, and Relevance Definition

- **Cohort size:** `144` verified CC0 museum objects across `6` balanced classes (`24` objects per class), committed as `320px` max-side WebP thumbnails (`1.46 MiB` total thumbnails, `10.4 KiB` mean per image; `1.86 MiB` total `data/gallery/`).
- **Split:** Deterministic stratified disjoint split (`seed=42`):
  - **Searchable gallery:** `102` objects (`17` per class)
  - **Held-out sample queries:** `42` objects (`7` per class), strictly disjoint from the gallery
- **Classes:** `ceramics`, `botanical`, `landscape`, `textiles`, `timepieces`, `instruments`.
- **Units:** Retrieval scores are cosine similarities in `[-1, 1]` over L2-normalized float32 embeddings. Image dimensions are pixels (`px`); sizes are bytes / KiB / MiB; latency is milliseconds (`ms`); brightness and saturation are HSV channel means in `[0, 1]`; palette distance is symmetric weighted RGB distance in `[0, 1]`; dates are aggregated by integer `century`.
- **Relevance label:** Binary semantic equivalence — a gallery object is relevant to a query iff both share the same curated `semantic_class`. For arbitrary user uploads, ground-truth class is unknown, so `relevance_match` and `same_class` are returned as `null`.
- **Quality & leakage audit (`artifacts/eda.json`):**
  - `all_public_domain_cc0`: `true`
  - `unique_object_ids`: `true`, `unique_accession_numbers`: `true`, `unique_thumbnail_sha256`: `true`, `unique_source_urls`: `true`
  - `split_object_id_overlap`: `0`
  - `near_dup_dhash_threshold`: `6` (64-bit dHash Hamming distance) — `0` cross-split and `0` within-split near-duplicates (`min_cross_split_dhash_distance = 9`, `min_within_split_dhash_distance = 8`; earlier `<= 10` triggered false positives between a round watch and a crimson porcelain vase on uniform gray studio backdrops)
  - `max_cross_split_neural_cosine`: `0.9656` (two distinct front-on violins on studio gray backdrops: `504254` vs `504401`)
  - Missingness: `39` unknown artists, `2` unknown dates, `98` unspecified cultures, `66` empty tag lists
  - Orientations: `87` portrait, `20` square, `37` landscape

## Feature Representations

1. **`neural` (default, `960-d`):** `MobileNetV3-Large` FP16 ONNX pooled features with aspect-preserving square padding (`rgb=(245, 243, 239)`), bicubic resize to `224×224`, ImageNet mean/std normalization, and L2 normalization.
2. **`color_texture` (classical ablation, `448-d`):** Resized `128×128`; `2×2` spatial HSV joint histograms (`288-d`, weight `1.0`) + `4×4` grid × `8` unsigned Sobel gradient orientation bins (`128-d`, weight `0.9`) + `4×4` grayscale mean/std moments (`32-d`, weight `0.4`), L2-normalized.
3. **`color_hist` (baseline, `256-d`):** Resized `128×128`; L1-normalized joint HSV (`12×4×4 = 192-d`) concatenated with joint RGB (`4×4×4 = 64-d`), then L2-normalized.

## Measured Evaluation Results

### Primary Disjoint Split (`102` gallery / `42` held-out queries; `R = 17` relevant/class)

Theoretical `Recall@K` ceilings under standard `|rel ∩ top_K| / R`: `Recall@1 = 0.0588`, `Recall@5 = 0.2941`, `Recall@10 = 0.5882`, `Recall@20 = 1.0000`.

| Model | Dim | mAP | mAP@10 | Recall@5 | Recall@10 | Recall@20 | Precision@5 | Precision@10 | Hit@1 | Hit@5 | NDCG@10 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `neural` | 960 | **0.8921** | **0.9005** | **0.2801** | **0.5392** | **0.8683** | **0.9524** | **0.9167** | **1.0000** | **1.0000** | **0.9357** | **1.0000** |
| `color_texture` | 448 | 0.4841 | 0.4539 | 0.1919 | 0.3221 | 0.4692 | 0.6524 | 0.5476 | 0.6905 | 0.9762 | 0.5909 | 0.8083 |
| `color_hist` | 256 | 0.4148 | 0.3455 | 0.1499 | 0.2605 | 0.4230 | 0.5095 | 0.4429 | 0.6667 | 0.8810 | 0.4853 | 0.7673 |
| `random_expected` | 0 | 0.2014 | 0.0675 | 0.0490 | 0.0980 | 0.1961 | 0.1667 | 0.1667 | 0.1667 | 0.6062 | 0.1667 | 0.3610 |

### Paired Query-Level Bootstrap Deltas (`2000` resamples, `seed=2026`)

| Comparison | Metric | Mean Delta | 95% CI | Wins / Losses / Ties |
| --- | --- | ---: | --- | --- |
| `neural - color_hist` | `mAP` | `+0.4773` | `[+0.4262, +0.5294]` | `42 / 0 / 0` |
| `neural - color_hist` | `recall@5` | `+0.1303` | `[+0.1022, +0.1569]` | `36 / 0 / 6` |
| `neural - color_hist` | `recall@10` | `+0.2787` | `[+0.2325, +0.3263]` | `41 / 0 / 1` |
| `neural - color_hist` | `hit@1` | `+0.3333` | `[+0.1905, +0.4762]` | `14 / 0 / 28` |
| `neural - color_hist` | `ndcg@10` | `+0.4503` | `[+0.3724, +0.5314]` | `42 / 0 / 0` |
| `neural - color_texture` | `mAP` | `+0.4080` | `[+0.3602, +0.4578]` | `42 / 0 / 0` |
| `color_texture - color_hist` | `mAP` | `+0.0693` | `[+0.0157, +0.1202]` | `28 / 14 / 0` |

### 5-Fold Stratified Cross-Validation Stability Check (`144` objects)

| Model | mAP (mean ± std) | Hit@1 (mean ± std) | MRR mean | Recall@10 mean |
| --- | --- | --- | ---: | ---: |
| `neural` | `0.8812 ± 0.0325` | `0.9700 ± 0.0341` | `0.9772` | `0.4732` |
| `color_texture` | `0.4747 ± 0.0386` | `0.7333 ± 0.0913` | `0.8128` | `0.2824` |
| `color_hist` | `0.4058 ± 0.0263` | `0.6517 ± 0.1375` | `0.7544` | `0.2380` |

Fold-level `neural` mAPs: `[0.9048, 0.8860, 0.9188, 0.8539, 0.8425]`.

### Per-Class AP (`neural` vs `color_hist`, primary split, `7` queries/class)

| Class | `neural` AP | `color_hist` AP | `neural` P@5 | `neural` NDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| `textiles` | 0.9405 | 0.3897 | 1.0000 | 0.9895 |
| `instruments` | 0.9354 | 0.4173 | 0.9714 | 0.9787 |
| `timepieces` | 0.9300 | 0.4139 | 1.0000 | 0.9818 |
| `ceramics` | 0.8636 | 0.5018 | 0.9714 | 0.9086 |
| `landscape` | 0.8472 | 0.4281 | 0.8571 | 0.8659 |
| `botanical` | 0.8358 | 0.3378 | 0.9143 | 0.8894 |

### Qualitative Examples

- **Largest neural gain (`194018`, *Clock-watch*, `timepieces`):** `neural AP = 0.9568` (top-3 all `timepieces`: `208691`, `193401`, `822719`) vs `color_hist AP = 0.1808` (top-3 all `ceramics` vases sharing a gray studio backdrop).
- **Second largest gain (`385749`, *Winged passionflower*, `botanical`):** `neural AP = 1.0000` vs `color_hist AP = 0.2405`.
- **Hardest query (`459968`, vibrant pastel *Landscape*, `landscape`):** `neural AP = 0.3124` (rank 1 `landscape` `359362`, ranks 2–3 colorful `textiles` `452624` and `227752`), still above `color_hist AP = 0.1272`.

## File Paths

- Curated offline gallery: `data/gallery/manifest.json`, `data/gallery/attribution.csv`, `data/gallery/curated_ids.json`, `data/gallery/thumbs/*.webp` (`144` files)
- Verified artifacts: `artifacts/index_meta.json`, `artifacts/embeddings.npz`, `artifacts/eda.json`, `artifacts/evaluation.json`
- Visual backbone: `artifacts/models/mobilenet_v3_large_emb_fp16.onnx`, `artifacts/models/model_card.json`
- Python package: `src/lensfind/{__init__,cli,config,eda,evaluation,features,hashing,ingestion,schemas,service,store}.py`
- Scripts: `scripts/{curate_met,export_backbone,build_artifacts}.py`
- Tests: `tests/test_{evaluation,features,ingestion_verify,service,store_integrity}.py`
- Licensing: `THIRD_PARTY_NOTICES.md`

## API Contract & Examples

Serving entrypoint: `lensfind.service:app` (100% offline; zero `/ingest` endpoint; CORS opt-in via `LENSFIND_CORS_ORIGINS` comma-separated env var).

| Method & Path | Purpose | Key Params / Body |
| --- | --- | --- |
| `GET /health` | Readiness + artifact hash verification status | — |
| `GET /meta` | Run ID, classes, departments, cultures, century range, models, model card, upload limits, SHA-256 map | — |
| `GET /gallery` | Paginated attributed gallery browser | `semantic_class`, `department`, `culture`, `century_min`, `century_max`, `q`, `split` (`gallery`/`query`/`all`), `limit` (`1..200`), `offset` |
| `GET /samples` | Disjoint held-out query samples (`split == "query"`) | `semantic_class` |
| `GET /objects/{object_id}` | Full object metadata + attribution + nearest gallery neighbors | `neighbor_k` (`1..20`) |
| `GET /thumbnails/{object_id}` | Verified local `image/webp` thumbnail (`nosniff`, immutable cache) | `object_id > 0` |
| `GET /eda` | Full verified `eda.json` payload | — |
| `GET /evaluation` | Full verified `evaluation.json` payload | — |
| `GET /search/sample/{object_id}` | Search gallery by sample (`disjoint`) or gallery object (`excluded_self: true`) | `model` (`neural`/`color_texture`/`color_hist`), `k` (`1..50`), metadata filters |
| `POST /search/sample` | Same as GET with JSON body | `{object_id, model, k, filters}` |
| `POST /search/upload` | Safe bounded in-memory image upload search (`persisted: false`) | `multipart/form-data`: `file` (JPEG/PNG/WEBP, `<= 5 MiB`), `model`, `k`, filter fields |

### Example: `GET /search/sample/194018?model=neural&k=3`

```json
{
  "run_id": "lf-e54226945136",
  "model": "neural",
  "returned_k": 3,
  "total_candidates": 102,
  "elapsed_ms": 1.78,
  "query": {
    "mode": "sample",
    "object_id": 194018,
    "title": "Clock-watch",
    "semantic_class": "timepieces",
    "is_disjoint_from_gallery": true
  },
  "baseline_comparison": {
    "baseline_model": "color_hist",
    "overlap_at_k": 0,
    "jaccard_at_k": 0.0,
    "baseline_top_ids": [192854, 192801, 747045],
    "selected_hits_in_class": 3,
    "baseline_hits_in_class": 0,
    "spearman_rank_corr": 0.0347
  },
  "hits": [
    {
      "rank": 1,
      "object_id": 208691,
      "score": 0.7665,
      "title": "Triple-cased watch",
      "semantic_class": "timepieces",
      "evidence": {
        "cosine_similarity": 0.7665,
        "neural_similarity": 0.7665,
        "color_hist_similarity": 0.2788,
        "color_texture_similarity": 0.8574,
        "baseline_rank": 49,
        "rank_delta_vs_baseline": 48,
        "color_palette_distance": 0.0564,
        "shared_tags": [],
        "same_department": true,
        "same_class": true
      }
    }
  ]
}
```

### Example: `curl` upload search

```bash
curl -X POST "http://127.0.0.1:8000/search/upload" \
  -F "file=@sample.webp" \
  -F "model=neural" \
  -F "k=5" \
  -F "semantic_class=ceramics"
```

## Verification & Test Commands

```bash
uv sync --offline --frozen
uv run --offline lensfind verify
uv run --offline pytest -v
uv run --offline ruff check .
uv run --offline python scripts/build_artifacts.py
uv run --offline uvicorn lensfind.service:app --host 127.0.0.1 --port 8000
```

## Limitations

1. **Small curated cohort (`144` objects, `42` primary-split queries):** While paired bootstrap 95% CIs (`+0.4262` to `+0.5294` mAP) and 5-fold CV (`0.8812 ± 0.0325`) confirm a large gap over color features, `Hit@1 = 1.0000` on the single primary split slightly overstates generalization (`0.9700 ± 0.0341` in 5-fold CV).
2. **Studio backdrop and department homogeneity:** `instruments` (`24/24` Musical Instruments) and `timepieces` (`24/24` European Sculpture and Decorative Arts) are photographed on uniform gray museum backdrops; this aids neural silhouette cues (and misleads global color histograms) more strongly than unconstrained real-world photos. Two companion botanical sheets (`388415`, `388416`) share artist style (`cosine = 0.8661`).
3. **Thumbnail resolution (`320px` max side):** Fine brushwork, hallmarks, and inscriptions are compressed for compact offline distribution (`1.46 MiB`).
4. **Coarse binary class relevance:** Evaluation rewards matching one of 6 broad object categories; within-class fine-grained ranking (e.g., matching blue-and-white porcelain specifically) is inspected qualitatively via score/palette evidence rather than graded ground-truth annotations.
5. **Pretrained ImageNet inductive bias:** `MobileNetV3-Large` (`IMAGENET1K_V2`) is strong on object categories and textures but is not a text-image vision-language model (no text-to-image query support).
6. **Starlette test warning:** `fastapi.testclient.TestClient` emits one upstream `StarletteDeprecationWarning` recommending `httpx2`; tests pass cleanly with locked `httpx==0.29.0`.

## Handoff

Branch `feat/analytics` contains the complete, verified, deterministic, offline analytical core and typed FastAPI backend (`lensfind.service:app`). Ready for lead review and subsequent web UI construction (consume `/meta`, `/gallery`, `/samples`, `/thumbnails/{id}`, `/eda`, `/evaluation`, `/search/sample`, and `/search/upload`), screenshots, CI, and deployment.

## Product handoff · December 2026

The lead integrated the interactive client in web/ after independent checks of the analytical branch. Browser tests exercise the built client on desktop and phone against FastAPI. Use README.md for Docker, exports and startup. This supersedes preliminary notes assigning the interface to a future owner.
