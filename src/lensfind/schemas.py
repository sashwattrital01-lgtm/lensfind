"""Typed Pydantic v2 schemas for LensFind manifests, artifacts, and API contracts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SemanticClass = Literal[
    "ceramics",
    "botanical",
    "landscape",
    "textiles",
    "timepieces",
    "instruments",
]
SplitName = Literal["gallery", "query"]
ModelId = Literal["neural", "color_hist", "color_texture"]


class ColorSwatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hex: str = Field(pattern=r"^#[0-9a-f]{6}$")
    rgb: list[int] = Field(min_length=3, max_length=3)
    weight: float = Field(ge=0.0, le=1.0)


class GalleryObject(BaseModel):
    model_config = ConfigDict(extra="forbid")

    object_id: int = Field(gt=0)
    accession_number: str
    title: str
    artist: str
    date: str
    century: int | None = None
    department: str
    classification: str
    object_name: str
    medium: str
    dimensions: str
    culture: str
    credit_line: str
    tags: list[str]
    source_name: str
    license: Literal["CC0 1.0"]
    license_url: str
    is_public_domain: Literal[True]
    object_url: str
    source_image_url: str
    attribution: str
    semantic_class: SemanticClass
    split: SplitName
    thumbnail_path: str
    thumbnail_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    aspect_ratio: float = Field(gt=0.0)
    file_bytes: int = Field(gt=0)
    dhash: str = Field(pattern=r"^[0-9a-f]{16}$")
    brightness_mean: float = Field(ge=0.0, le=1.0)
    saturation_mean: float = Field(ge=0.0, le=1.0)
    dominant_colors: list[ColorSwatch] = Field(min_length=1, max_length=5)


class GalleryManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str
    source_name: str
    source_api: str
    license: Literal["CC0 1.0"]
    license_url: str
    curation_policy: str
    relevance_definition: str
    split_seed: int
    near_dup_dhash_threshold: int
    total_objects: int = Field(gt=0)
    gallery_count: int = Field(gt=0)
    query_count: int = Field(gt=0)
    class_counts: dict[str, dict[str, int]]
    objects: list[GalleryObject]


class ModelCard(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    family: str
    source_package: str
    source_weights: str
    license: str
    license_url: str
    quantization: str
    onnx_filename: str
    onnx_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    onnx_bytes: int = Field(gt=0)
    input_name: str
    output_name: str
    input_shape: list[int]
    embedding_dim: int = Field(gt=0)
    preprocessing: dict[str, object]
    notes: str


class IndexMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str
    run_id: str
    package_version: str
    source_name: str
    license: str
    license_url: str
    total_objects: int
    gallery_count: int
    query_count: int
    class_order: list[str]
    model_ids: list[str]
    neural_model_card: ModelCard
    embedding_dims: dict[str, int]
    artifact_sha256: dict[str, str]
    thumbnail_tree_sha256: str
    split_seed: int
    relevance_definition: str


class GalleryObjectView(GalleryObject):
    thumbnail_url: str


class GalleryListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total: int
    offset: int
    limit: int
    filters_applied: dict[str, object]
    items: list[GalleryObjectView]


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["healthy"]
    ready: bool
    run_id: str
    package_version: str
    gallery_count: int
    query_count: int
    classes: list[str]
    models: list[str]
    artifact_hashes_verified: bool
    offline_only: Literal[True] = True


class UploadLimits(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_bytes: int
    allowed_formats: list[str]
    allowed_content_types: list[str]
    max_pixels: int
    max_side: int
    min_side: int
    in_memory_only: Literal[True] = True


class MetaResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    package_version: str
    schema_version: str
    source_name: str
    license: str
    license_url: str
    relevance_definition: str
    classes: list[dict[str, object]]
    departments: list[str]
    cultures: list[str]
    century_range: dict[str, int | None]
    split_summary: dict[str, int]
    models: list[dict[str, object]]
    neural_model_card: ModelCard
    upload_limits: UploadLimits
    artifact_hashes: dict[str, str]
    offline_only: Literal[True] = True


class SampleListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total: int
    semantic_class: str | None = None
    items: list[GalleryObjectView]


class SearchFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    semantic_class: SemanticClass | None = None
    department: str | None = None
    culture: str | None = None
    century_min: int | None = None
    century_max: int | None = None


class SampleSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    object_id: int = Field(gt=0)
    model: ModelId = "neural"
    k: int = Field(default=10, ge=1, le=50)
    filters: SearchFilters = Field(default_factory=SearchFilters)


class ScoreEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cosine_similarity: float
    neural_similarity: float
    color_hist_similarity: float
    color_texture_similarity: float
    baseline_rank: int | None = None
    rank_delta_vs_baseline: int | None = None
    color_palette_distance: float = Field(ge=0.0, le=1.0)
    shared_tags: list[str]
    same_department: bool
    same_class: bool | None = None


class SearchHit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rank: int = Field(ge=1)
    object_id: int = Field(gt=0)
    score: float
    relevance_match: bool | None = None
    evidence: ScoreEvidence
    item: GalleryObjectView


class QuerySummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["sample", "gallery_object", "upload"]
    object_id: int | None = None
    title: str | None = None
    semantic_class: SemanticClass | None = None
    split: SplitName | None = None
    is_disjoint_from_gallery: bool
    excluded_self: bool
    thumbnail_url: str | None = None
    format: str | None = None
    width: int | None = None
    height: int | None = None
    byte_length: int | None = None
    dominant_colors: list[ColorSwatch]
    persisted: Literal[False] = False


class BaselineComparison(BaseModel):
    model_config = ConfigDict(extra="forbid")

    baseline_model: Literal["color_hist"] = "color_hist"
    overlap_at_k: int = Field(ge=0)
    jaccard_at_k: float = Field(ge=0.0, le=1.0)
    baseline_top_ids: list[int]
    selected_hits_in_class: int | None = None
    baseline_hits_in_class: int | None = None
    spearman_rank_corr: float | None = None


class SearchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    model: ModelId
    model_label: str
    requested_k: int
    returned_k: int
    total_candidates: int
    elapsed_ms: float
    filters_applied: dict[str, object]
    relevance_definition: str
    query: QuerySummary
    baseline_comparison: BaselineComparison
    hits: list[SearchHit]


class ObjectDetailResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item: GalleryObjectView
    run_id: str
    nearest_gallery_neighbors: list[SearchHit]
