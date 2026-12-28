"""Offline deterministic artifact builder for LensFind.

Reads only committed local data/gallery/manifest.json, data/gallery/thumbs/*.webp,
and artifacts/models/{onnx + model_card.json}. Produces:
  - artifacts/embeddings.npz
  - artifacts/eda.json
  - artifacts/evaluation.json
  - artifacts/index_meta.json
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from lensfind.config import (  # noqa: E402
    ARTIFACTS_DIR,
    CLASS_ORDER,
    EDA_PATH,
    EMBEDDINGS_PATH,
    EVALUATION_PATH,
    INDEX_META_PATH,
    MANIFEST_PATH,
    MODEL_CARD_PATH,
    MODEL_LABELS,
    MODELS_DIR,
    PACKAGE_VERSION,
    SCHEMA_VERSION,
)
from lensfind.eda import compute_eda  # noqa: E402
from lensfind.evaluation import build_evaluation_report  # noqa: E402
from lensfind.features import (  # noqa: E402
    OnnxVisualEmbedder,
    extract_color_hist,
    extract_color_texture,
)
from lensfind.hashing import read_json, sha256_file, write_json_deterministic  # noqa: E402
from lensfind.ingestion import compute_thumbnail_tree_sha256, load_and_verify_manifest  # noqa: E402
from lensfind.schemas import IndexMeta, ModelCard  # noqa: E402


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_and_verify_manifest(MANIFEST_PATH, REPO_ROOT, verify_decode=True)
    model_card = ModelCard.model_validate(read_json(MODEL_CARD_PATH))
    onnx_path = MODELS_DIR / model_card.onnx_filename
    embedder = OnnxVisualEmbedder(onnx_path, model_card)

    object_ids: list[int] = []
    labels: list[str] = []
    splits: list[str] = []
    object_meta: dict[int, dict[str, object]] = {}

    neural_vecs: list[np.ndarray] = []
    color_hist_vecs: list[np.ndarray] = []
    color_tex_vecs: list[np.ndarray] = []

    for obj in manifest.objects:
        thumb_path = REPO_ROOT / obj.thumbnail_path
        with Image.open(thumb_path) as im:
            rgb = im.convert("RGB")
            neural_vecs.append(embedder.embed(rgb))
            color_hist_vecs.append(extract_color_hist(rgb))
            color_tex_vecs.append(extract_color_texture(rgb))
        object_ids.append(obj.object_id)
        labels.append(obj.semantic_class)
        splits.append(obj.split)
        object_meta[obj.object_id] = {"title": obj.title, "department": obj.department}

    emb_neural = np.stack(neural_vecs, axis=0).astype(np.float32)
    emb_color = np.stack(color_hist_vecs, axis=0).astype(np.float32)
    emb_tex = np.stack(color_tex_vecs, axis=0).astype(np.float32)

    embeddings_by_model = {
        "neural": emb_neural,
        "color_texture": emb_tex,
        "color_hist": emb_color,
    }
    embedding_dims = {k: int(v.shape[1]) for k, v in embeddings_by_model.items()}

    # Save deterministic uncompressed .npz (zip timestamps vary if compressed via savez)
    # Using deterministic zip metadata ensures byte-identical embeddings.npz across rebuilds!
    import zipfile

    with zipfile.ZipFile(EMBEDDINGS_PATH, mode="w", compression=zipfile.ZIP_STORED) as zf:
        arrays = {
            "object_ids": np.asarray(object_ids, dtype=np.int64),
            "splits": np.asarray(splits, dtype="U8"),
            "neural": emb_neural,
            "color_texture": emb_tex,
            "color_hist": emb_color,
        }
        for name in sorted(arrays):
            import io

            buf = io.BytesIO()
            np.save(buf, arrays[name], allow_pickle=False)
            zi = zipfile.ZipInfo(f"{name}.npy", date_time=(2026, 1, 1, 0, 0, 0))
            zf.writestr(zi, buf.getvalue())

    eda_payload = compute_eda(
        manifest,
        neural_embeddings=emb_neural,
        embedding_object_ids=object_ids,
    )
    eval_payload = build_evaluation_report(
        embeddings_by_model=embeddings_by_model,
        object_ids=object_ids,
        labels=labels,
        splits=splits,
        class_order=list(CLASS_ORDER),
        object_meta=object_meta,
        model_labels=MODEL_LABELS,
        model_dims=embedding_dims,
        split_seed=manifest.split_seed,
        relevance_definition=manifest.relevance_definition,
    )

    eda_sha = write_json_deterministic(EDA_PATH, eda_payload)
    eval_sha = write_json_deterministic(EVALUATION_PATH, eval_payload)
    emb_sha = sha256_file(EMBEDDINGS_PATH)
    manifest_sha = sha256_file(MANIFEST_PATH)
    model_card_sha = sha256_file(MODEL_CARD_PATH)
    onnx_sha = sha256_file(onnx_path)
    tree_sha = compute_thumbnail_tree_sha256(manifest)

    artifact_sha256 = {
        "manifest.json": manifest_sha,
        "eda.json": eda_sha,
        "evaluation.json": eval_sha,
        "embeddings.npz": emb_sha,
        "models/model_card.json": model_card_sha,
        f"models/{model_card.onnx_filename}": onnx_sha,
    }
    run_id_seed = "|".join(f"{k}={v}" for k, v in sorted(artifact_sha256.items()))
    run_id = hashlib.sha256(run_id_seed.encode("utf-8")).hexdigest()[:12]

    index_meta = IndexMeta(
        schema_version=SCHEMA_VERSION,
        run_id=f"lf-{run_id}",
        package_version=PACKAGE_VERSION,
        source_name=manifest.source_name,
        license=manifest.license,
        license_url=manifest.license_url,
        total_objects=manifest.total_objects,
        gallery_count=manifest.gallery_count,
        query_count=manifest.query_count,
        class_order=list(CLASS_ORDER),
        model_ids=["neural", "color_texture", "color_hist"],
        neural_model_card=model_card,
        embedding_dims=embedding_dims,
        artifact_sha256=artifact_sha256,
        thumbnail_tree_sha256=tree_sha,
        split_seed=manifest.split_seed,
        relevance_definition=manifest.relevance_definition,
    )
    write_json_deterministic(INDEX_META_PATH, index_meta.model_dump(mode="json"))

    print(f"Built run_id={index_meta.run_id}")
    for row in eval_payload["leaderboard"]:
        print(
            f"  {row['model_id']:16s} dim={row['embedding_dim']:4d} "
            f"mAP={row['mAP']:.4f} R@5={row['recall@5']:.4f} R@10={row['recall@10']:.4f} "
            f"H@1={row['hit@1']:.4f} H@5={row['hit@5']:.4f} MRR={row['mrr']:.4f}"
        )


if __name__ == "__main__":
    main()
