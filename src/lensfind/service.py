"""Typed offline FastAPI service for LensFind image retrieval."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from .config import (
    DEFAULT_K,
    MAX_K,
    MAX_UPLOAD_BYTES,
    MIN_K,
    PACKAGE_VERSION,
    UPLOAD_CHUNK_BYTES,
)
from .features import (
    CorruptImageError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
)
from .schemas import (
    GalleryListResponse,
    HealthResponse,
    MetaResponse,
    ModelId,
    ObjectDetailResponse,
    SampleListResponse,
    SampleSearchRequest,
    SearchFilters,
    SearchResponse,
    SemanticClass,
)
from .store import ArtifactIntegrityError, LensFindStore, ObjectNotFoundError


def _build_filters(
    semantic_class: SemanticClass | None,
    department: str | None,
    culture: str | None,
    century_min: int | None,
    century_max: int | None,
) -> SearchFilters:
    if century_min is not None and century_max is not None and century_min > century_max:
        raise HTTPException(
            status_code=422,
            detail="century_min must be less than or equal to century_max.",
        )
    return SearchFilters(
        semantic_class=semantic_class,
        department=department or None,
        culture=culture or None,
        century_min=century_min,
        century_max=century_max,
    )


async def _read_upload_bounded(upload: UploadFile, max_bytes: int = MAX_UPLOAD_BYTES) -> bytes:
    """Read an UploadFile strictly in memory, aborting immediately if max_bytes is exceeded."""
    chunks: list[bytes] = []
    total = 0
    try:
        while True:
            chunk = await upload.read(UPLOAD_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise PayloadTooLargeError(
                    f"Uploaded image exceeds maximum allowed size of {max_bytes} bytes."
                )
            chunks.append(chunk)
    finally:
        await upload.close()
    return b"".join(chunks)


def create_app(store: LensFindStore | None = None) -> FastAPI:
    """Create the typed offline LensFind FastAPI application."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        if fastapi_app.state.store is None:
            fastapi_app.state.store = LensFindStore.load()
        yield

    fastapi_app = FastAPI(
        title="LensFind API",
        description=(
            "Offline content-based image retrieval over a verified CC0 "
            "Metropolitan Museum of Art Open Access gallery."
        ),
        version=PACKAGE_VERSION,
        lifespan=lifespan,
    )
    fastapi_app.state.store = store

    cors_env = os.getenv("LENSFIND_CORS_ORIGINS", "").strip()
    if cors_env:
        origins = [o.strip() for o in cors_env.split(",") if o.strip()]
        fastapi_app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )

    def _get_store(request: Request) -> LensFindStore:
        active: LensFindStore | None = request.app.state.store
        if active is None:
            try:
                active = LensFindStore.load()
                request.app.state.store = active
            except ArtifactIntegrityError as exc:
                raise HTTPException(
                    status_code=503,
                    detail=f"Artifact store unavailable or failed verification: {exc}",
                ) from exc
        return active

    @fastapi_app.get("/", tags=["system"])
    def root(request: Request) -> dict[str, Any]:
        active = _get_store(request)
        return {
            "service": "lensfind",
            "version": PACKAGE_VERSION,
            "run_id": active.index_meta.run_id,
            "status": "ready",
            "offline_only": True,
            "docs": "/docs",
        }

    @fastapi_app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(request: Request) -> HealthResponse:
        return _get_store(request).health()

    @fastapi_app.get("/meta", response_model=MetaResponse, tags=["system"])
    def meta(request: Request) -> MetaResponse:
        return _get_store(request).meta()

    @fastapi_app.get("/gallery", response_model=GalleryListResponse, tags=["gallery"])
    def list_gallery(
        request: Request,
        semantic_class: SemanticClass | None = None,
        department: str | None = None,
        culture: str | None = None,
        century_min: int | None = None,
        century_max: int | None = None,
        q: Annotated[str | None, Query(max_length=120)] = None,
        split: Annotated[str, Query(pattern=r"^(gallery|query|all)$")] = "gallery",
        limit: Annotated[int, Query(ge=1, le=200)] = 40,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> GalleryListResponse:
        if century_min is not None and century_max is not None and century_min > century_max:
            raise HTTPException(
                status_code=422,
                detail="century_min must be less than or equal to century_max.",
            )
        return _get_store(request).list_gallery(
            semantic_class=semantic_class,
            department=department,
            culture=culture,
            century_min=century_min,
            century_max=century_max,
            q=q,
            split=split,
            limit=limit,
            offset=offset,
        )

    @fastapi_app.get("/samples", response_model=SampleListResponse, tags=["gallery"])
    def list_samples(
        request: Request,
        semantic_class: SemanticClass | None = None,
    ) -> SampleListResponse:
        return _get_store(request).list_samples(semantic_class=semantic_class)

    @fastapi_app.get("/objects/{object_id}", response_model=ObjectDetailResponse, tags=["gallery"])
    def get_object(
        request: Request,
        object_id: int,
        neighbor_k: Annotated[int, Query(ge=1, le=20)] = 6,
    ) -> ObjectDetailResponse:
        if object_id <= 0:
            raise HTTPException(status_code=422, detail="object_id must be positive.")
        try:
            return _get_store(request).get_object_detail(object_id, neighbor_k=neighbor_k)
        except ObjectNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @fastapi_app.get("/thumbnails/{object_id}", tags=["gallery"])
    def get_thumbnail(request: Request, object_id: int) -> Response:
        if object_id <= 0:
            raise HTTPException(status_code=422, detail="object_id must be positive.")
        try:
            raw = _get_store(request).read_thumbnail_bytes(object_id)
        except ObjectNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ArtifactIntegrityError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return Response(
            content=raw,
            media_type="image/webp",
            headers={
                "Cache-Control": "public, max-age=86400, immutable",
                "X-Content-Type-Options": "nosniff",
            },
        )

    @fastapi_app.get("/eda", tags=["analytics"])
    def get_eda(request: Request) -> dict[str, Any]:
        return _get_store(request).eda_data

    @fastapi_app.get("/evaluation", tags=["analytics"])
    def get_evaluation(request: Request) -> dict[str, Any]:
        return _get_store(request).evaluation_data

    @fastapi_app.get("/search/sample/{object_id}", response_model=SearchResponse, tags=["search"])
    def search_sample_get(
        request: Request,
        object_id: int,
        model: ModelId = "neural",
        k: Annotated[int, Query(ge=MIN_K, le=MAX_K)] = DEFAULT_K,
        semantic_class: SemanticClass | None = None,
        department: str | None = None,
        culture: str | None = None,
        century_min: int | None = None,
        century_max: int | None = None,
    ) -> SearchResponse:
        if object_id <= 0:
            raise HTTPException(status_code=422, detail="object_id must be positive.")
        filters = _build_filters(semantic_class, department, culture, century_min, century_max)
        try:
            return _get_store(request).search_by_object(
                object_id=object_id,
                model=model,
                k=k,
                filters=filters,
            )
        except ObjectNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @fastapi_app.post("/search/sample", response_model=SearchResponse, tags=["search"])
    def search_sample_post(
        request: Request,
        body: SampleSearchRequest,
    ) -> SearchResponse:
        if (
            body.filters.century_min is not None
            and body.filters.century_max is not None
            and body.filters.century_min > body.filters.century_max
        ):
            raise HTTPException(
                status_code=422,
                detail="century_min must be less than or equal to century_max.",
            )
        try:
            return _get_store(request).search_by_object(
                object_id=body.object_id,
                model=body.model,
                k=body.k,
                filters=body.filters,
            )
        except ObjectNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @fastapi_app.post("/search/upload", response_model=SearchResponse, tags=["search"])
    async def search_upload(
        request: Request,
        file: Annotated[UploadFile, File(description="JPEG, PNG, or WEBP image (max 5 MiB)")],
        model: Annotated[ModelId, Form()] = "neural",
        k: Annotated[int, Form(ge=MIN_K, le=MAX_K)] = DEFAULT_K,
        semantic_class: Annotated[SemanticClass | None, Form()] = None,
        department: Annotated[str | None, Form()] = None,
        culture: Annotated[str | None, Form()] = None,
        century_min: Annotated[int | None, Form()] = None,
        century_max: Annotated[int | None, Form()] = None,
    ) -> SearchResponse:
        filters = _build_filters(semantic_class, department, culture, century_min, century_max)
        raw_bytes: bytes = b""
        try:
            raw_bytes = await _read_upload_bounded(file, max_bytes=MAX_UPLOAD_BYTES)
            return _get_store(request).search_by_upload_bytes(
                raw_bytes=raw_bytes,
                model=model,
                k=k,
                filters=filters,
            )
        except PayloadTooLargeError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except UnsupportedMediaTypeError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc
        except CorruptImageError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            # Release in-memory buffer reference promptly; zero disk retention.
            raw_bytes = b""

    return fastapi_app


app = create_app()
