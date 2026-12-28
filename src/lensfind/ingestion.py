"""Offline verification of the curated CC0 gallery manifest and thumbnails."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from .config import MANIFEST_PATH, NEAR_DUP_DHASH_THRESHOLD, REPO_ROOT
from .hashing import hamming_distance_hex, read_json, sha256_bytes, sha256_file
from .schemas import GalleryManifest


class ManifestIntegrityError(RuntimeError):
    """Raised when the local curated gallery manifest or thumbnails fail verification."""


def compute_thumbnail_tree_sha256(manifest: GalleryManifest) -> str:
    """Compute a deterministic aggregate SHA-256 over all sorted thumbnail records."""
    entries = sorted(
        (obj.object_id, obj.thumbnail_path, obj.thumbnail_sha256) for obj in manifest.objects
    )
    payload = "\n".join(f"{oid}:{rel}:{digest}" for oid, rel, digest in entries) + "\n"
    return sha256_bytes(payload.encode("utf-8"))


def load_and_verify_manifest(
    manifest_path: Path = MANIFEST_PATH,
    repo_root: Path = REPO_ROOT,
    *,
    verify_decode: bool = False,
) -> GalleryManifest:
    """Load and cryptographically verify gallery manifest and every local thumbnail."""
    if not manifest_path.is_file():
        raise ManifestIntegrityError(f"Gallery manifest not found: {manifest_path}")

    try:
        raw = read_json(manifest_path)
        manifest = GalleryManifest.model_validate(raw)
    except Exception as exc:
        raise ManifestIntegrityError(f"Invalid gallery manifest schema: {exc}") from exc

    if manifest.license != "CC0 1.0":
        raise ManifestIntegrityError(f"Unexpected dataset license: {manifest.license}")

    if len(manifest.objects) != manifest.total_objects:
        raise ManifestIntegrityError(
            f"total_objects mismatch: header={manifest.total_objects}, rows={len(manifest.objects)}"
        )

    seen_ids: set[int] = set()
    seen_sha: set[str] = set()
    gallery_ids: set[int] = set()
    query_ids: set[int] = set()
    resolved_root = repo_root.resolve()

    for obj in manifest.objects:
        if obj.object_id in seen_ids:
            raise ManifestIntegrityError(f"Duplicate object_id in manifest: {obj.object_id}")
        seen_ids.add(obj.object_id)

        if not obj.is_public_domain or obj.license != "CC0 1.0":
            raise ManifestIntegrityError(
                f"Object {obj.object_id} is not verified CC0 public domain."
            )

        if obj.split == "gallery":
            gallery_ids.add(obj.object_id)
        else:
            query_ids.add(obj.object_id)

        # Prevent path escape outside repo_root
        thumb_path = (resolved_root / obj.thumbnail_path).resolve()
        try:
            thumb_path.relative_to(resolved_root)
        except ValueError as exc:
            raise ManifestIntegrityError(
                f"Thumbnail path escapes repository root for {obj.object_id}: {obj.thumbnail_path}"
            ) from exc

        if not thumb_path.is_file():
            raise ManifestIntegrityError(
                f"Missing thumbnail for object {obj.object_id}: {thumb_path}"
            )

        actual_size = thumb_path.stat().st_size
        if actual_size != obj.file_bytes:
            raise ManifestIntegrityError(
                f"Thumbnail size mismatch for {obj.object_id}: "
                f"expected {obj.file_bytes}, got {actual_size}"
            )

        actual_sha = sha256_file(thumb_path)
        if actual_sha != obj.thumbnail_sha256:
            raise ManifestIntegrityError(
                f"Thumbnail SHA-256 mismatch for {obj.object_id}: "
                f"expected {obj.thumbnail_sha256}, got {actual_sha}"
            )

        if actual_sha in seen_sha:
            raise ManifestIntegrityError(f"Duplicate thumbnail content SHA-256: {actual_sha}")
        seen_sha.add(actual_sha)

        if verify_decode:
            with Image.open(thumb_path) as im:
                im.load()
                if im.size != (obj.width, obj.height):
                    raise ManifestIntegrityError(
                        f"Thumbnail dimensions mismatch for {obj.object_id}: "
                        f"expected {(obj.width, obj.height)}, got {im.size}"
                    )

    if len(gallery_ids) != manifest.gallery_count:
        raise ManifestIntegrityError(
            f"gallery_count mismatch: header={manifest.gallery_count}, actual={len(gallery_ids)}"
        )
    if len(query_ids) != manifest.query_count:
        raise ManifestIntegrityError(
            f"query_count mismatch: header={manifest.query_count}, actual={len(query_ids)}"
        )
    if gallery_ids & query_ids:
        raise ManifestIntegrityError("Split leakage: gallery and query share object_ids.")

    # Verify no cross-split near-duplicates via dHash
    g_objs = [o for o in manifest.objects if o.split == "gallery"]
    q_objs = [o for o in manifest.objects if o.split == "query"]
    for qo in q_objs:
        for go in g_objs:
            dist = hamming_distance_hex(qo.dhash, go.dhash)
            if dist <= NEAR_DUP_DHASH_THRESHOLD:
                raise ManifestIntegrityError(
                    f"Cross-split perceptual near-duplicate detected: "
                    f"query {qo.object_id} vs gallery {go.object_id} (dHash distance {dist})"
                )

    return manifest
