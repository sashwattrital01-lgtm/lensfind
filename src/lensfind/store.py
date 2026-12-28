"""Verified offline artifact store and explainable cosine similarity retrieval engine."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    ALLOWED_CONTENT_TYPES,
    ALLOWED_IMAGE_FORMATS,
    ARTIFACTS_DIR,
    CLASS_DESCRIPTIONS,
    CLASS_ORDER,
    DEFAULT_K,
    MANIFEST_PATH,
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_SIDE,
    MAX_UPLOAD_BYTES,
    MIN_IMAGE_SIDE,
    MODEL_LABELS,
    PACKAGE_VERSION,
    REPO_ROOT,
    SCHEMA_VERSION,
)
from .features import (
    OnnxVisualEmbedder,
    decode_image_bytes,
    extract_color_hist,
    extract_color_summary,
    extract_color_texture,
    palette_distance,
)
from .hashing import read_json, sha256_file
from .ingestion import (
    ManifestIntegrityError,
    compute_thumbnail_tree_sha256,
    load_and_verify_manifest,
)
from .schemas import (
    BaselineComparison,
    GalleryListResponse,
    GalleryManifest,
    GalleryObject,
    GalleryObjectView,
    HealthResponse,
    IndexMeta,
    MetaResponse,
    ModelCard,
    ModelId,
    ObjectDetailResponse,
    QuerySummary,
    SampleListResponse,
    ScoreEvidence,
    SearchFilters,
    SearchHit,
    SearchResponse,
    UploadLimits,
)


class ArtifactIntegrityError(RuntimeError):
    """Raised when any committed artifact is missing, corrupt, or fails hash verification."""


class ObjectNotFoundError(KeyError):
    """Raised when an object_id is not present in the verified gallery manifest."""


def _spearman_corr(ranks_a: list[int], ranks_b: list[int]) -> float | None:
    """Compute Spearman rank correlation between two aligned integer rank arrays."""
    n = len(ranks_a)
    if n < 3:
        return None
    a = np.asarray(ranks_a, dtype=np.float64)
    b = np.asarray(ranks_b, dtype=np.float64)
    a_c = a - a.mean()
    b_c = b - b.mean()
    denom = float(np.linalg.norm(a_c) * np.linalg.norm(b_c))
    if denom < 1e-12:
        return None
    return round(float(np.dot(a_c, b_c) / denom), 4)


def _to_view(obj: GalleryObject) -> GalleryObjectView:
    return GalleryObjectView(
        **obj.model_dump(),
        thumbnail_url=f"/thumbnails/{obj.object_id}",
    )


def _verify_file_hash(path: Path, expected_sha: str, label: str) -> None:
    if not path.is_file():
        raise ArtifactIntegrityError(f"Required artifact missing ({label}): {path}")
    actual = sha256_file(path)
    if actual != expected_sha:
        raise ArtifactIntegrityError(
            f"Artifact SHA-256 mismatch for {label}: expected {expected_sha}, got {actual}"
        )


def _validate_embedding_matrix(
    arr: np.ndarray, expected_rows: int, expected_dim: int, name: str
) -> np.ndarray:
    if arr.ndim != 2 or arr.shape != (expected_rows, expected_dim):
        raise ArtifactIntegrityError(
            f"Embedding matrix '{name}' shape mismatch: expected {(expected_rows, expected_dim)}, "
            f"got {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ArtifactIntegrityError(f"Embedding matrix '{name}' contains NaN or Inf values.")
    norms = np.linalg.norm(arr, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ArtifactIntegrityError(f"Embedding matrix '{name}' rows are not L2-normalized.")
    return np.asarray(arr, dtype=np.float32)


class LensFindStore:
    """Thread-safe read-only offline store backed by verified local artifacts."""

    def __init__(
        self,
        *,
        repo_root: Path,
        manifest: GalleryManifest,
        index_meta: IndexMeta,
        model_card: ModelCard,
        eda_data: dict[str, Any],
        evaluation_data: dict[str, Any],
        embeddings: dict[str, np.ndarray],
        embedder: OnnxVisualEmbedder,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.manifest = manifest
        self.index_meta = index_meta
        self.model_card = model_card
        self.eda_data = eda_data
        self.evaluation_data = evaluation_data
        self.embeddings = embeddings
        self.embedder = embedder

        self.objects_by_id: dict[int, GalleryObject] = {o.object_id: o for o in manifest.objects}
        self.id_to_row: dict[int, int] = {o.object_id: i for i, o in enumerate(manifest.objects)}
        self.gallery_objects: list[GalleryObject] = [
            o for o in manifest.objects if o.split == "gallery"
        ]
        self.query_objects: list[GalleryObject] = [
            o for o in manifest.objects if o.split == "query"
        ]

        self.departments: list[str] = sorted({o.department for o in manifest.objects})
        self.cultures: list[str] = sorted({o.culture for o in manifest.objects})
        centuries = [o.century for o in manifest.objects if o.century is not None]
        self.century_min: int | None = min(centuries) if centuries else None
        self.century_max: int | None = max(centuries) if centuries else None

    @classmethod
    def load(
        cls,
        *,
        repo_root: Path = REPO_ROOT,
        manifest_path: Path = MANIFEST_PATH,
        artifacts_dir: Path = ARTIFACTS_DIR,
    ) -> LensFindStore:
        """Load and cryptographically verify local manifest, thumbnails, model, and artifacts."""
        index_meta_path = artifacts_dir / "index_meta.json"
        if not index_meta_path.is_file():
            raise ArtifactIntegrityError(f"Missing index metadata: {index_meta_path}")
        try:
            index_meta = IndexMeta.model_validate(read_json(index_meta_path))
        except Exception as exc:
            raise ArtifactIntegrityError(f"Invalid index_meta.json: {exc}") from exc

        try:
            manifest = load_and_verify_manifest(manifest_path=manifest_path, repo_root=repo_root)
        except ManifestIntegrityError as exc:
            raise ArtifactIntegrityError(str(exc)) from exc

        # Verify manifest hash & thumbnail tree hash
        _verify_file_hash(
            manifest_path,
            index_meta.artifact_sha256["manifest.json"],
            "manifest.json",
        )
        tree_sha = compute_thumbnail_tree_sha256(manifest)
        if tree_sha != index_meta.thumbnail_tree_sha256:
            raise ArtifactIntegrityError(
                f"Thumbnail tree SHA-256 mismatch: expected {index_meta.thumbnail_tree_sha256}, "
                f"got {tree_sha}"
            )

        eda_path = artifacts_dir / "eda.json"
        eval_path = artifacts_dir / "evaluation.json"
        emb_path = artifacts_dir / "embeddings.npz"
        model_card_path = artifacts_dir / "models" / "model_card.json"

        _verify_file_hash(eda_path, index_meta.artifact_sha256["eda.json"], "eda.json")
        _verify_file_hash(
            eval_path, index_meta.artifact_sha256["evaluation.json"], "evaluation.json"
        )
        _verify_file_hash(emb_path, index_meta.artifact_sha256["embeddings.npz"], "embeddings.npz")
        _verify_file_hash(
            model_card_path,
            index_meta.artifact_sha256["models/model_card.json"],
            "models/model_card.json",
        )

        try:
            model_card = ModelCard.model_validate(read_json(model_card_path))
        except Exception as exc:
            raise ArtifactIntegrityError(f"Invalid model_card.json: {exc}") from exc

        onnx_path = artifacts_dir / "models" / model_card.onnx_filename
        _verify_file_hash(
            onnx_path,
            index_meta.artifact_sha256[f"models/{model_card.onnx_filename}"],
            f"models/{model_card.onnx_filename}",
        )

        try:
            embedder = OnnxVisualEmbedder(onnx_path, model_card)
        except Exception as exc:
            raise ArtifactIntegrityError(f"Failed to initialize ONNX backbone: {exc}") from exc

        eda_data = read_json(eda_path)
        evaluation_data = read_json(eval_path)

        expected_ids = [o.object_id for o in manifest.objects]
        expected_splits = [o.split for o in manifest.objects]
        try:
            with np.load(emb_path, allow_pickle=False) as data:
                npz_ids = [int(x) for x in data["object_ids"].tolist()]
                npz_splits = [str(x) for x in data["splits"].tolist()]
                if npz_ids != expected_ids:
                    raise ArtifactIntegrityError(
                        "embeddings.npz object_ids do not match manifest order."
                    )
                if npz_splits != expected_splits:
                    raise ArtifactIntegrityError(
                        "embeddings.npz splits do not match manifest splits."
                    )
                embeddings = {}
                for mid in ("neural", "color_hist", "color_texture"):
                    if mid not in data:
                        raise ArtifactIntegrityError(f"embeddings.npz missing array '{mid}'.")
                    embeddings[mid] = _validate_embedding_matrix(
                        data[mid],
                        expected_rows=len(expected_ids),
                        expected_dim=index_meta.embedding_dims[mid],
                        name=mid,
                    )
        except ArtifactIntegrityError:
            raise
        except Exception as exc:
            raise ArtifactIntegrityError(f"Corrupt embeddings.npz archive: {exc}") from exc

        return cls(
            repo_root=repo_root,
            manifest=manifest,
            index_meta=index_meta,
            model_card=model_card,
            eda_data=eda_data,
            evaluation_data=evaluation_data,
            embeddings=embeddings,
            embedder=embedder,
        )

    def health(self) -> HealthResponse:
        return HealthResponse(
            status="healthy",
            ready=True,
            run_id=self.index_meta.run_id,
            package_version=PACKAGE_VERSION,
            gallery_count=self.manifest.gallery_count,
            query_count=self.manifest.query_count,
            classes=list(CLASS_ORDER),
            models=list(self.index_meta.model_ids),
            artifact_hashes_verified=True,
        )

    def meta(self) -> MetaResponse:
        classes_info = [
            {
                "id": cls,
                "description": CLASS_DESCRIPTIONS[cls],
                **self.manifest.class_counts[cls],
            }
            for cls in CLASS_ORDER
            if cls in self.manifest.class_counts
        ]
        models_info = [
            {
                "id": mid,
                "label": MODEL_LABELS[mid],
                "embedding_dim": self.index_meta.embedding_dims[mid],
                "is_default": mid == "neural",
            }
            for mid in ("neural", "color_texture", "color_hist")
        ]
        return MetaResponse(
            run_id=self.index_meta.run_id,
            package_version=PACKAGE_VERSION,
            schema_version=SCHEMA_VERSION,
            source_name=self.manifest.source_name,
            license=self.manifest.license,
            license_url=self.manifest.license_url,
            relevance_definition=self.manifest.relevance_definition,
            classes=classes_info,
            departments=self.departments,
            cultures=self.cultures,
            century_range={"min": self.century_min, "max": self.century_max},
            split_summary={
                "total": self.manifest.total_objects,
                "gallery": self.manifest.gallery_count,
                "query": self.manifest.query_count,
            },
            models=models_info,
            neural_model_card=self.model_card,
            upload_limits=UploadLimits(
                max_bytes=MAX_UPLOAD_BYTES,
                allowed_formats=sorted(ALLOWED_IMAGE_FORMATS),
                allowed_content_types=sorted(ALLOWED_CONTENT_TYPES),
                max_pixels=MAX_IMAGE_PIXELS,
                max_side=MAX_IMAGE_SIDE,
                min_side=MIN_IMAGE_SIDE,
            ),
            artifact_hashes=self.index_meta.artifact_sha256,
        )

    def list_gallery(
        self,
        *,
        semantic_class: str | None = None,
        department: str | None = None,
        culture: str | None = None,
        century_min: int | None = None,
        century_max: int | None = None,
        q: str | None = None,
        split: str = "gallery",
        limit: int = 40,
        offset: int = 0,
    ) -> GalleryListResponse:
        if split == "gallery":
            pool = self.gallery_objects
        elif split == "query":
            pool = self.query_objects
        else:
            pool = self.manifest.objects

        q_norm = q.strip().lower() if q else None
        filtered = []
        for obj in pool:
            if semantic_class and obj.semantic_class != semantic_class:
                continue
            if department and obj.department != department:
                continue
            if culture and obj.culture != culture:
                continue
            if century_min is not None and (obj.century is None or obj.century < century_min):
                continue
            if century_max is not None and (obj.century is None or obj.century > century_max):
                continue
            if q_norm:
                haystack = " ".join(
                    [
                        obj.title,
                        obj.artist,
                        obj.medium,
                        obj.object_name,
                        obj.department,
                        " ".join(obj.tags),
                    ]
                ).lower()
                if q_norm not in haystack:
                    continue
            filtered.append(obj)

        page = filtered[offset : offset + limit]
        return GalleryListResponse(
            total=len(filtered),
            offset=offset,
            limit=limit,
            filters_applied={
                "split": split,
                "semantic_class": semantic_class,
                "department": department,
                "culture": culture,
                "century_min": century_min,
                "century_max": century_max,
                "q": q,
            },
            items=[_to_view(o) for o in page],
        )

    def list_samples(self, *, semantic_class: str | None = None) -> SampleListResponse:
        items = [
            _to_view(o)
            for o in self.query_objects
            if semantic_class is None or o.semantic_class == semantic_class
        ]
        return SampleListResponse(total=len(items), semantic_class=semantic_class, items=items)

    def read_thumbnail_bytes(self, object_id: int) -> bytes:
        obj = self.objects_by_id.get(object_id)
        if obj is None:
            raise ObjectNotFoundError(f"Unknown object_id: {object_id}")
        path = (self.repo_root / obj.thumbnail_path).resolve()
        try:
            path.relative_to(self.repo_root)
        except ValueError as exc:
            raise ArtifactIntegrityError("Thumbnail path escaped repository root.") from exc
        if not path.is_file():
            raise ArtifactIntegrityError(f"Thumbnail file missing for object_id={object_id}.")
        return path.read_bytes()

    def get_object_detail(self, object_id: int, *, neighbor_k: int = 6) -> ObjectDetailResponse:
        obj = self.objects_by_id.get(object_id)
        if obj is None:
            raise ObjectNotFoundError(f"Unknown object_id: {object_id}")
        search_res = self.search_by_object(object_id=object_id, model="neural", k=neighbor_k)
        return ObjectDetailResponse(
            item=_to_view(obj),
            run_id=self.index_meta.run_id,
            nearest_gallery_neighbors=search_res.hits,
        )

    def _filter_candidates(
        self,
        filters: SearchFilters,
        *,
        exclude_object_id: int | None = None,
    ) -> list[GalleryObject]:
        out: list[GalleryObject] = []
        for obj in self.gallery_objects:
            if exclude_object_id is not None and obj.object_id == exclude_object_id:
                continue
            if filters.semantic_class and obj.semantic_class != filters.semantic_class:
                continue
            if filters.department and obj.department != filters.department:
                continue
            if filters.culture and obj.culture != filters.culture:
                continue
            if filters.century_min is not None and (
                obj.century is None or obj.century < filters.century_min
            ):
                continue
            if filters.century_max is not None and (
                obj.century is None or obj.century > filters.century_max
            ):
                continue
            out.append(obj)
        return out

    def _rank_candidates(
        self,
        *,
        query_vecs: dict[str, np.ndarray],
        query_summary: QuerySummary,
        query_tags: set[str],
        query_department: str | None,
        model: ModelId,
        k: int,
        filters: SearchFilters,
        exclude_object_id: int | None,
        t0: float,
    ) -> SearchResponse:
        candidates = self._filter_candidates(filters, exclude_object_id=exclude_object_id)
        n_cand = len(candidates)
        if n_cand == 0:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return SearchResponse(
                run_id=self.index_meta.run_id,
                model=model,
                model_label=MODEL_LABELS[model],
                requested_k=k,
                returned_k=0,
                total_candidates=0,
                elapsed_ms=elapsed_ms,
                filters_applied=filters.model_dump(),
                relevance_definition=self.manifest.relevance_definition,
                query=query_summary,
                baseline_comparison=BaselineComparison(
                    overlap_at_k=0,
                    jaccard_at_k=0.0,
                    baseline_top_ids=[],
                    selected_hits_in_class=0 if query_summary.semantic_class else None,
                    baseline_hits_in_class=0 if query_summary.semantic_class else None,
                    spearman_rank_corr=None,
                ),
                hits=[],
            )

        cand_rows = [self.id_to_row[o.object_id] for o in candidates]
        cand_ids = [o.object_id for o in candidates]

        sims_by_model: dict[str, np.ndarray] = {}
        for mid in ("neural", "color_hist", "color_texture"):
            sims_by_model[mid] = self.embeddings[mid][cand_rows] @ query_vecs[mid]

        sel_scores = sims_by_model[model]
        base_scores = sims_by_model["color_hist"]

        sel_order = sorted(range(n_cand), key=lambda i: (-float(sel_scores[i]), cand_ids[i]))
        base_order = sorted(range(n_cand), key=lambda i: (-float(base_scores[i]), cand_ids[i]))

        sel_rank_map = {pos_idx: r + 1 for r, pos_idx in enumerate(sel_order)}
        base_rank_map = {pos_idx: r + 1 for r, pos_idx in enumerate(base_order)}

        returned_k = min(k, n_cand)
        top_sel = sel_order[:returned_k]
        top_base = base_order[:returned_k]

        top_sel_ids = {cand_ids[i] for i in top_sel}
        top_base_ids = {cand_ids[i] for i in top_base}
        overlap = len(top_sel_ids & top_base_ids)
        union = len(top_sel_ids | top_base_ids) or 1

        q_class = query_summary.semantic_class
        hits: list[SearchHit] = []
        for rank_idx, cand_pos in enumerate(top_sel, start=1):
            cand = candidates[cand_pos]
            base_rank = base_rank_map[cand_pos]
            same_cls = (cand.semantic_class == q_class) if q_class is not None else None
            shared_tags = sorted(query_tags & set(cand.tags)) if query_tags else []
            hits.append(
                SearchHit(
                    rank=rank_idx,
                    object_id=cand.object_id,
                    score=round(float(sel_scores[cand_pos]), 4),
                    relevance_match=same_cls,
                    evidence=ScoreEvidence(
                        cosine_similarity=round(float(sel_scores[cand_pos]), 4),
                        neural_similarity=round(float(sims_by_model["neural"][cand_pos]), 4),
                        color_hist_similarity=round(
                            float(sims_by_model["color_hist"][cand_pos]), 4
                        ),
                        color_texture_similarity=round(
                            float(sims_by_model["color_texture"][cand_pos]), 4
                        ),
                        baseline_rank=base_rank,
                        rank_delta_vs_baseline=base_rank - rank_idx,
                        color_palette_distance=palette_distance(
                            query_summary.dominant_colors, cand.dominant_colors
                        ),
                        shared_tags=shared_tags,
                        same_department=(
                            query_department is not None and cand.department == query_department
                        ),
                        same_class=same_cls,
                    ),
                    item=_to_view(cand),
                )
            )

        sel_in_class = (
            sum(1 for i in top_sel if candidates[i].semantic_class == q_class)
            if q_class is not None
            else None
        )
        base_in_class = (
            sum(1 for i in top_base if candidates[i].semantic_class == q_class)
            if q_class is not None
            else None
        )
        spearman = _spearman_corr(
            [sel_rank_map[i] for i in range(n_cand)],
            [base_rank_map[i] for i in range(n_cand)],
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return SearchResponse(
            run_id=self.index_meta.run_id,
            model=model,
            model_label=MODEL_LABELS[model],
            requested_k=k,
            returned_k=returned_k,
            total_candidates=n_cand,
            elapsed_ms=elapsed_ms,
            filters_applied=filters.model_dump(),
            relevance_definition=self.manifest.relevance_definition,
            query=query_summary,
            baseline_comparison=BaselineComparison(
                overlap_at_k=overlap,
                jaccard_at_k=round(overlap / union, 4),
                baseline_top_ids=[cand_ids[i] for i in top_base[:5]],
                selected_hits_in_class=sel_in_class,
                baseline_hits_in_class=base_in_class,
                spearman_rank_corr=spearman,
            ),
            hits=hits,
        )

    def search_by_object(
        self,
        *,
        object_id: int,
        model: ModelId = "neural",
        k: int = DEFAULT_K,
        filters: SearchFilters | None = None,
    ) -> SearchResponse:
        t0 = time.perf_counter()
        obj = self.objects_by_id.get(object_id)
        if obj is None:
            raise ObjectNotFoundError(f"Unknown object_id: {object_id}")
        row = self.id_to_row[object_id]
        query_vecs = {
            mid: self.embeddings[mid][row] for mid in ("neural", "color_hist", "color_texture")
        }
        is_disjoint = obj.split == "query"
        q_summary = QuerySummary(
            mode="sample" if is_disjoint else "gallery_object",
            object_id=obj.object_id,
            title=obj.title,
            semantic_class=obj.semantic_class,
            split=obj.split,
            is_disjoint_from_gallery=is_disjoint,
            excluded_self=not is_disjoint,
            thumbnail_url=f"/thumbnails/{obj.object_id}",
            width=obj.width,
            height=obj.height,
            byte_length=obj.file_bytes,
            dominant_colors=obj.dominant_colors,
        )
        return self._rank_candidates(
            query_vecs=query_vecs,
            query_summary=q_summary,
            query_tags=set(obj.tags),
            query_department=obj.department,
            model=model,
            k=k,
            filters=filters or SearchFilters(),
            exclude_object_id=None if is_disjoint else obj.object_id,
            t0=t0,
        )

    def search_by_upload_bytes(
        self,
        *,
        raw_bytes: bytes,
        model: ModelId = "neural",
        k: int = DEFAULT_K,
        filters: SearchFilters | None = None,
    ) -> SearchResponse:
        """Decode and search an uploaded image strictly in memory without disk retention."""
        t0 = time.perf_counter()
        pil_rgb, info = decode_image_bytes(raw_bytes)
        try:
            _, _, swatches = extract_color_summary(pil_rgb, n_colors=5)
            query_vecs = {
                "neural": self.embedder.embed(pil_rgb),
                "color_hist": extract_color_hist(pil_rgb),
                "color_texture": extract_color_texture(pil_rgb),
            }
        finally:
            pil_rgb.close()

        q_summary = QuerySummary(
            mode="upload",
            is_disjoint_from_gallery=True,
            excluded_self=False,
            format=info.format,
            width=info.width,
            height=info.height,
            byte_length=info.byte_length,
            dominant_colors=swatches,
        )
        return self._rank_candidates(
            query_vecs=query_vecs,
            query_summary=q_summary,
            query_tags=set(),
            query_department=None,
            model=model,
            k=k,
            filters=filters or SearchFilters(),
            exclude_object_id=None,
            t0=t0,
        )
