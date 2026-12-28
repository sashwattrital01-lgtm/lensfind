"""Offline integrity checks on the curated CC0 gallery manifest and thumbnails."""

from __future__ import annotations

from lensfind.config import ATTRIBUTION_CSV_PATH, CLASS_ORDER, MANIFEST_PATH, REPO_ROOT
from lensfind.ingestion import load_and_verify_manifest


def test_curated_manifest_verified_cc0_and_disjoint() -> None:
    manifest = load_and_verify_manifest(MANIFEST_PATH, REPO_ROOT, verify_decode=True)
    assert manifest.license == "CC0 1.0"
    assert manifest.total_objects == manifest.gallery_count + manifest.query_count
    assert manifest.gallery_count > manifest.query_count > 0

    g_ids = {o.object_id for o in manifest.objects if o.split == "gallery"}
    q_ids = {o.object_id for o in manifest.objects if o.split == "query"}
    assert len(g_ids & q_ids) == 0

    for cls in CLASS_ORDER:
        assert cls in manifest.class_counts
        assert manifest.class_counts[cls]["gallery"] >= 10
        assert manifest.class_counts[cls]["query"] >= 5

    for obj in manifest.objects:
        assert obj.is_public_domain is True
        assert obj.license == "CC0 1.0"
        assert "Public Domain (CC0 1.0)" in obj.attribution
        assert obj.object_url.startswith("https://www.metmuseum.org/")
        assert obj.width <= 320 and obj.height <= 320

    assert ATTRIBUTION_CSV_PATH.is_file()
    lines = ATTRIBUTION_CSV_PATH.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == manifest.total_objects + 1
