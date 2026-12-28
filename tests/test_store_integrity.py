"""Tests verifying LensFindStore fails visibly on missing, corrupt, or tampered artifacts."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from lensfind.config import ARTIFACTS_DIR, GALLERY_DIR, REPO_ROOT
from lensfind.store import ArtifactIntegrityError, LensFindStore


def _copy_bundle(tmp_path: Path) -> tuple[Path, Path, Path]:
    fake_root = tmp_path / "repo"
    dst_gallery = fake_root / "data" / "gallery"
    dst_artifacts = fake_root / "artifacts"
    shutil.copytree(GALLERY_DIR, dst_gallery)
    shutil.copytree(ARTIFACTS_DIR, dst_artifacts)
    return fake_root, dst_gallery / "manifest.json", dst_artifacts


def test_store_loads_clean_bundle() -> None:
    store = LensFindStore.load()
    h = store.health()
    assert h.ready is True
    assert h.artifact_hashes_verified is True


def test_store_rejects_missing_index_meta(tmp_path: Path) -> None:
    fake_root, manifest_path, artifacts_dir = _copy_bundle(tmp_path)
    (artifacts_dir / "index_meta.json").unlink()
    with pytest.raises(ArtifactIntegrityError, match="index_meta"):
        LensFindStore.load(
            repo_root=fake_root,
            manifest_path=manifest_path,
            artifacts_dir=artifacts_dir,
        )


def test_store_rejects_tampered_embeddings(tmp_path: Path) -> None:
    fake_root, manifest_path, artifacts_dir = _copy_bundle(tmp_path)
    emb_path = artifacts_dir / "embeddings.npz"
    raw = bytearray(emb_path.read_bytes())
    raw[-1] ^= 0xFF
    emb_path.write_bytes(bytes(raw))
    with pytest.raises(ArtifactIntegrityError, match="SHA-256 mismatch"):
        LensFindStore.load(
            repo_root=fake_root,
            manifest_path=manifest_path,
            artifacts_dir=artifacts_dir,
        )


def test_store_rejects_tampered_thumbnail(tmp_path: Path) -> None:
    fake_root, manifest_path, artifacts_dir = _copy_bundle(tmp_path)
    thumb = next((fake_root / "data" / "gallery" / "thumbs").glob("*.webp"))
    thumb.write_bytes(thumb.read_bytes() + b"\x00")
    with pytest.raises(ArtifactIntegrityError, match="mismatch"):
        LensFindStore.load(
            repo_root=fake_root,
            manifest_path=manifest_path,
            artifacts_dir=artifacts_dir,
        )


def test_store_rejects_tampered_onnx_model(tmp_path: Path) -> None:
    fake_root, manifest_path, artifacts_dir = _copy_bundle(tmp_path)
    onnx_file = next((artifacts_dir / "models").glob("*.onnx"))
    onnx_file.write_bytes(onnx_file.read_bytes() + b"\x01")
    with pytest.raises(ArtifactIntegrityError, match="SHA-256 mismatch"):
        LensFindStore.load(
            repo_root=fake_root,
            manifest_path=manifest_path,
            artifacts_dir=artifacts_dir,
        )
    assert REPO_ROOT.is_dir()
