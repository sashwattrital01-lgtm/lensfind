"""Exploratory data analysis, quality checks, and split leakage auditing."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from .config import CLASS_ORDER, NEAR_DUP_DHASH_THRESHOLD
from .hashing import hamming_distance_hex
from .schemas import GalleryManifest


def _stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": round(float(arr.min()), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "median": round(float(np.median(arr)), 4),
        "mean": round(float(arr.mean()), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "max": round(float(arr.max()), 4),
        "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
    }


def compute_eda(
    manifest: GalleryManifest,
    neural_embeddings: np.ndarray | None = None,
    embedding_object_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Compute dataset quality checks, distributions, visual stats, and leakage audit."""
    objs = manifest.objects
    gallery_objs = [o for o in objs if o.split == "gallery"]
    query_objs = [o for o in objs if o.split == "query"]

    # Uniqueness and license verification
    object_ids = [o.object_id for o in objs]
    accession_numbers = [o.accession_number for o in objs if o.accession_number]
    sha256s = [o.thumbnail_sha256 for o in objs]
    urls = [o.source_image_url for o in objs]

    non_cc0 = [o.object_id for o in objs if not o.is_public_domain or o.license != "CC0 1.0"]
    missing_artist = sum(1 for o in objs if not o.artist or o.artist.lower() == "unknown artist")
    missing_date = sum(1 for o in objs if not o.date or o.date.lower() == "unknown")
    missing_culture = sum(1 for o in objs if not o.culture or o.culture.lower() == "unspecified")
    missing_tags = sum(1 for o in objs if len(o.tags) == 0)

    # Near-duplicate audit via perceptual dHash Hamming distance
    cross_split_near_dups: list[dict[str, Any]] = []
    within_split_near_dups: list[dict[str, Any]] = []
    min_cross_dhash = 64
    min_within_dhash = 64
    for i in range(len(objs)):
        for j in range(i + 1, len(objs)):
            dist = hamming_distance_hex(objs[i].dhash, objs[j].dhash)
            if objs[i].split != objs[j].split:
                min_cross_dhash = min(min_cross_dhash, dist)
                if dist <= NEAR_DUP_DHASH_THRESHOLD:
                    cross_split_near_dups.append(
                        {
                            "a": objs[i].object_id,
                            "b": objs[j].object_id,
                            "dhash_distance": dist,
                        }
                    )
            else:
                min_within_dhash = min(min_within_dhash, dist)
                if dist <= NEAR_DUP_DHASH_THRESHOLD:
                    within_split_near_dups.append(
                        {
                            "a": objs[i].object_id,
                            "b": objs[j].object_id,
                            "dhash_distance": dist,
                        }
                    )

    # Optional neural cosine max cross-split similarity check
    max_cross_neural_sim: float | None = None
    top_cross_pairs: list[dict[str, Any]] = []
    if neural_embeddings is not None and embedding_object_ids is not None:
        id_to_idx = {oid: idx for idx, oid in enumerate(embedding_object_ids)}
        g_idx = [id_to_idx[o.object_id] for o in gallery_objs]
        q_idx = [id_to_idx[o.object_id] for o in query_objs]
        sims = neural_embeddings[q_idx] @ neural_embeddings[g_idx].T
        max_cross_neural_sim = round(float(sims.max()), 4)
        flat_top = np.argsort(-sims.ravel())[:5]
        for flat_i in flat_top:
            qi, gi = divmod(int(flat_i), len(g_idx))
            top_cross_pairs.append(
                {
                    "query_id": query_objs[qi].object_id,
                    "gallery_id": gallery_objs[gi].object_id,
                    "query_class": query_objs[qi].semantic_class,
                    "gallery_class": gallery_objs[gi].semantic_class,
                    "neural_cosine": round(float(sims[qi, gi]), 4),
                }
            )

    # Distributions
    dept_counts = dict(Counter(o.department for o in objs).most_common())
    culture_counts = dict(Counter(o.culture for o in objs).most_common(12))
    century_counts = dict(
        sorted(
            Counter(str(o.century) for o in objs if o.century is not None).items(),
            key=lambda kv: int(kv[0]),
        )
    )
    tag_counts = dict(Counter(tag for o in objs for tag in o.tags).most_common(20))

    # Per-class visual profiles
    per_class_stats: dict[str, dict[str, Any]] = {}
    for cls in CLASS_ORDER:
        sub = [o for o in objs if o.semantic_class == cls]
        if not sub:
            continue
        per_class_stats[cls] = {
            "total": len(sub),
            "gallery": sum(1 for o in sub if o.split == "gallery"),
            "query": sum(1 for o in sub if o.split == "query"),
            "brightness_mean": round(float(np.mean([o.brightness_mean for o in sub])), 4),
            "saturation_mean": round(float(np.mean([o.saturation_mean for o in sub])), 4),
            "aspect_ratio_mean": round(float(np.mean([o.aspect_ratio for o in sub])), 4),
            "top_departments": dict(Counter(o.department for o in sub).most_common(3)),
            "sample_palette": [s.hex for s in sub[0].dominant_colors[:3]],
        }

    # Orientation breakdown
    portrait = sum(1 for o in objs if o.aspect_ratio < 0.9)
    squareish = sum(1 for o in objs if 0.9 <= o.aspect_ratio <= 1.1)
    landscape_orient = sum(1 for o in objs if o.aspect_ratio > 1.1)

    total_thumb_bytes = sum(o.file_bytes for o in objs)
    overlap_ids = len(set(o.object_id for o in gallery_objs) & set(o.object_id for o in query_objs))

    return {
        "cohort": {
            "source_name": manifest.source_name,
            "license": manifest.license,
            "total_objects": len(objs),
            "gallery_count": len(gallery_objs),
            "query_count": len(query_objs),
            "n_classes": len(per_class_stats),
            "total_thumbnail_bytes": total_thumb_bytes,
            "avg_thumbnail_bytes": round(total_thumb_bytes / len(objs), 1),
        },
        "quality_checks": {
            "all_public_domain_cc0": len(non_cc0) == 0,
            "non_cc0_ids": non_cc0,
            "unique_object_ids": len(set(object_ids)) == len(object_ids),
            "unique_accession_numbers": len(set(accession_numbers)) == len(accession_numbers),
            "unique_thumbnail_sha256": len(set(sha256s)) == len(sha256s),
            "unique_source_urls": len(set(urls)) == len(urls),
            "split_object_id_overlap": overlap_ids,
            "near_dup_dhash_threshold": NEAR_DUP_DHASH_THRESHOLD,
            "min_cross_split_dhash_distance": min_cross_dhash,
            "min_within_split_dhash_distance": min_within_dhash,
            "cross_split_near_duplicates": cross_split_near_dups,
            "within_split_near_duplicates": within_split_near_dups,
            "max_cross_split_neural_cosine": max_cross_neural_sim,
            "top_cross_split_neural_pairs": top_cross_pairs,
        },
        "missingness": {
            "unknown_artist_count": missing_artist,
            "unknown_date_count": missing_date,
            "unspecified_culture_count": missing_culture,
            "empty_tags_count": missing_tags,
        },
        "visual_distributions": {
            "width_px": _stats([float(o.width) for o in objs]),
            "height_px": _stats([float(o.height) for o in objs]),
            "aspect_ratio": _stats([o.aspect_ratio for o in objs]),
            "file_bytes": _stats([float(o.file_bytes) for o in objs]),
            "brightness_mean": _stats([o.brightness_mean for o in objs]),
            "saturation_mean": _stats([o.saturation_mean for o in objs]),
            "orientation_counts": {
                "portrait": portrait,
                "square": squareish,
                "landscape": landscape_orient,
            },
        },
        "class_profiles": per_class_stats,
        "department_counts": dept_counts,
        "culture_counts_top12": culture_counts,
        "century_counts": century_counts,
        "top_tags": tag_counts,
    }
