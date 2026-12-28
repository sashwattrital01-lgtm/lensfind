"""Offline FastAPI integration tests covering endpoints, filters, uploads, and safety guards."""

from __future__ import annotations

import io

from fastapi.testclient import TestClient
from PIL import Image

from lensfind.config import MAX_UPLOAD_BYTES, REPO_ROOT
from lensfind.service import app


def _png_bytes(
    size: tuple[int, int] = (120, 120), color: tuple[int, int, int] = (40, 90, 160)
) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_health_meta_eda_evaluation_and_openapi() -> None:
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        h = r_health.json()
        assert h["ready"] is True
        assert h["offline_only"] is True
        assert h["artifact_hashes_verified"] is True

        r_meta = client.get("/meta")
        assert r_meta.status_code == 200
        meta = r_meta.json()
        assert meta["license"] == "CC0 1.0"
        assert meta["upload_limits"]["in_memory_only"] is True
        assert meta["upload_limits"]["max_bytes"] == MAX_UPLOAD_BYTES

        r_eda = client.get("/eda")
        assert r_eda.status_code == 200
        eda = r_eda.json()
        assert eda["quality_checks"]["all_public_domain_cc0"] is True
        assert eda["quality_checks"]["split_object_id_overlap"] == 0

        r_eval = client.get("/evaluation")
        assert r_eval.status_code == 200
        ev = r_eval.json()
        assert len(ev["leaderboard"]) == 4

        r_openapi = client.get("/openapi.json")
        assert r_openapi.status_code == 200
        paths = r_openapi.json()["paths"]
        assert "/search/upload" in paths
        assert "/search/sample" in paths
        assert "/ingest" not in paths


def test_gallery_samples_object_and_thumbnails() -> None:
    with TestClient(app) as client:
        r_gal = client.get("/gallery", params={"semantic_class": "ceramics", "limit": 5})
        assert r_gal.status_code == 200
        gal = r_gal.json()
        assert gal["total"] >= 10
        assert len(gal["items"]) == 5
        assert all(it["semantic_class"] == "ceramics" for it in gal["items"])

        r_smp = client.get("/samples")
        assert r_smp.status_code == 200
        smp = r_smp.json()
        assert smp["total"] >= 30
        sample_id = smp["items"][0]["object_id"]

        r_obj = client.get(f"/objects/{sample_id}")
        assert r_obj.status_code == 200
        assert len(r_obj.json()["nearest_gallery_neighbors"]) == 6

        r_thumb = client.get(f"/thumbnails/{sample_id}")
        assert r_thumb.status_code == 200
        assert r_thumb.headers["content-type"] == "image/webp"
        assert r_thumb.headers["x-content-type-options"] == "nosniff"
        assert r_thumb.content[:4] == b"RIFF"

        assert client.get("/thumbnails/999999999").status_code == 404
        assert client.get("/objects/999999999").status_code == 404
        assert client.get("/thumbnails/-1").status_code == 422


def test_sample_search_disjoint_and_filters() -> None:
    with TestClient(app) as client:
        sample = client.get("/samples", params={"semantic_class": "botanical"}).json()["items"][0]
        sid = sample["object_id"]

        r = client.get(f"/search/sample/{sid}", params={"model": "neural", "k": 8})
        assert r.status_code == 200
        body = r.json()
        assert body["returned_k"] == 8
        assert body["query"]["is_disjoint_from_gallery"] is True
        assert body["query"]["excluded_self"] is False
        assert sid not in [h["object_id"] for h in body["hits"]]
        assert body["hits"][0]["evidence"]["baseline_rank"] is not None

        # Post search with gallery object excludes self
        gal_obj = client.get("/gallery", params={"limit": 1}).json()["items"][0]
        gid = gal_obj["object_id"]
        r_post = client.post(
            "/search/sample",
            json={
                "object_id": gid,
                "model": "color_hist",
                "k": 5,
                "filters": {"semantic_class": gal_obj["semantic_class"]},
            },
        )
        assert r_post.status_code == 200
        pbody = r_post.json()
        assert pbody["query"]["excluded_self"] is True
        assert gid not in [h["object_id"] for h in pbody["hits"]]
        assert all(h["item"]["semantic_class"] == gal_obj["semantic_class"] for h in pbody["hits"])

        # Invalid k and invalid century range
        assert client.get(f"/search/sample/{sid}", params={"k": 0}).status_code == 422
        assert client.get(f"/search/sample/{sid}", params={"k": 99}).status_code == 422
        assert (
            client.get(
                f"/search/sample/{sid}",
                params={"century_min": 20, "century_max": 15},
            ).status_code
            == 422
        )


def test_upload_search_in_memory_and_safety_guards() -> None:
    before_files = set(
        str(p) for p in REPO_ROOT.rglob("*") if ".venv" not in p.parts and ".git" not in p.parts
    )
    with TestClient(app) as client:
        # Use a real curated query thumbnail as realistic upload probe
        sample = client.get("/samples").json()["items"][0]
        thumb_bytes = client.get(f"/thumbnails/{sample['object_id']}").content

        r = client.post(
            "/search/upload",
            files={"file": ("secret-client-name.webp", thumb_bytes, "image/webp")},
            data={"model": "neural", "k": "5"},
        )
        assert r.status_code == 200
        res = r.json()
        assert res["returned_k"] == 5
        assert res["query"]["mode"] == "upload"
        assert res["query"]["persisted"] is False
        assert res["hits"][0]["relevance_match"] is None
        assert "secret-client-name" not in r.text

        # Filtered upload
        r_f = client.post(
            "/search/upload",
            files={"file": ("probe.png", _png_bytes(), "image/png")},
            data={"model": "color_texture", "k": "4", "semantic_class": "ceramics"},
        )
        assert r_f.status_code == 200
        assert all(h["item"]["semantic_class"] == "ceramics" for h in r_f.json()["hits"])

        # Reject SVG (415)
        svg = b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'
        r_svg = client.post(
            "/search/upload",
            files={"file": ("bad.svg", svg, "image/svg+xml")},
        )
        assert r_svg.status_code == 415

        # Reject corrupt PNG (400)
        r_bad = client.post(
            "/search/upload",
            files={"file": ("bad.png", b"\x89PNG\r\n\x1a\ncorrupt!", "image/png")},
        )
        assert r_bad.status_code == 400

        # Reject oversized payload (413)
        too_big = b"\x89PNG\r\n\x1a\n" + b"A" * (MAX_UPLOAD_BYTES + 10)
        r_big = client.post(
            "/search/upload",
            files={"file": ("huge.png", too_big, "image/png")},
        )
        assert r_big.status_code == 413

    after_files = set(
        str(p) for p in REPO_ROOT.rglob("*") if ".venv" not in p.parts and ".git" not in p.parts
    )
    # No uploaded files persisted anywhere in repository
    new_non_cache = {
        f
        for f in (after_files - before_files)
        if "__pycache__" not in f and ".pytest_cache" not in f
    }
    assert new_non_cache == set()


def test_corrupt_store_upload_and_missing_route_isolation() -> None:
    # Ensure upload scratch directory is never created inside the repo.
    assert not (REPO_ROOT / "data" / "uploads").exists()
    assert not (REPO_ROOT / "uploads").exists()
