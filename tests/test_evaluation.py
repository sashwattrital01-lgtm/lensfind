"""Unit tests proving exact IR metric calculations, random baselines, and leakage guards."""

from __future__ import annotations

import numpy as np
import pytest

from lensfind.evaluation import (
    compute_query_metrics,
    evaluate_model,
    paired_bootstrap_delta,
    random_expected_metrics,
    stratified_kfold_cv,
)


def test_compute_query_metrics_perfect_ranking() -> None:
    ranked = ["a", "a", "b", "b", "c"]
    m = compute_query_metrics(ranked, "a", ks=(1, 2, 5))
    assert m["ap"] == pytest.approx(1.0)
    assert m["mrr"] == pytest.approx(1.0)
    assert m["recall@1"] == pytest.approx(0.5)
    assert m["precision@1"] == pytest.approx(1.0)
    assert m["recall@2"] == pytest.approx(1.0)
    assert m["ndcg@2"] == pytest.approx(1.0)
    assert m["hit@1"] == pytest.approx(1.0)


def test_compute_query_metrics_known_hand_calculated_case() -> None:
    # Relevant at ranks 2 and 4 out of 5 gallery items (R=2)
    ranked = ["b", "a", "c", "a", "b"]
    m = compute_query_metrics(ranked, "a", ks=(1, 2, 5))
    # AP = (1/2 * (1/2 + 2/4)) = 0.5
    assert m["ap"] == pytest.approx(0.5)
    assert m["mrr"] == pytest.approx(0.5)
    assert m["hit@1"] == pytest.approx(0.0)
    assert m["hit@2"] == pytest.approx(1.0)
    assert m["recall@2"] == pytest.approx(0.5)
    assert m["precision@2"] == pytest.approx(0.5)
    assert m["recall@5"] == pytest.approx(1.0)
    # NDCG@2: DCG = 1/log2(3), IDCG = 1/log2(2) + 1/log2(3)
    expected_ndcg2 = (1.0 / np.log2(3)) / (1.0 + 1.0 / np.log2(3))
    assert m["ndcg@2"] == pytest.approx(expected_ndcg2)


def test_random_expected_metrics_matches_monte_carlo() -> None:
    n_gallery = 12
    rel = {"a": 4, "b": 4, "c": 4}
    q_labels = ["a", "b", "c"]
    analytic = random_expected_metrics(n_gallery, rel, q_labels, ks=(1, 5))

    rng = np.random.default_rng(123)
    gallery = ["a"] * 4 + ["b"] * 4 + ["c"] * 4
    aps, mrrs, h1s, r5s = [], [], [], []
    for _ in range(4000):
        perm = rng.permutation(gallery).tolist()
        m = compute_query_metrics(perm, "a", ks=(1, 5))
        aps.append(m["ap"])
        mrrs.append(m["mrr"])
        h1s.append(m["hit@1"])
        r5s.append(m["recall@5"])

    assert analytic["ap"] == pytest.approx(float(np.mean(aps)), abs=0.02)
    assert analytic["mrr"] == pytest.approx(float(np.mean(mrrs)), abs=0.02)
    assert analytic["hit@1"] == pytest.approx(float(np.mean(h1s)), abs=0.02)
    assert analytic["recall@5"] == pytest.approx(float(np.mean(r5s)), abs=0.02)


def test_evaluate_model_rejects_overlap_leakage() -> None:
    emb = np.eye(2, dtype=np.float32)
    with pytest.raises(ValueError, match="leakage"):
        evaluate_model(
            model_id="test",
            query_emb=emb,
            gallery_emb=emb,
            query_labels=["a", "b"],
            gallery_labels=["a", "b"],
            query_ids=[1, 2],
            gallery_ids=[2, 3],
            class_order=["a", "b"],
        )


def test_paired_bootstrap_delta_positive_gain() -> None:
    good = [{"ap": 0.9, "recall@5": 0.8, "recall@10": 1.0, "hit@1": 1.0, "ndcg@10": 0.9}] * 10
    bad = [{"ap": 0.3, "recall@5": 0.2, "recall@10": 0.5, "hit@1": 0.0, "ndcg@10": 0.3}] * 10
    res = paired_bootstrap_delta(good, bad)
    assert res["mAP"]["mean_delta"] == pytest.approx(0.6)
    assert res["mAP"]["ci95_low"] == pytest.approx(0.6)
    assert res["mAP"]["wins"] == 10
    assert res["mAP"]["losses"] == 0


def test_stratified_kfold_cv_runs_deterministically() -> None:
    rng = np.random.default_rng(7)
    # Two clean clusters
    emb_a = np.tile(np.array([1.0, 0.0], dtype=np.float32), (10, 1)) + rng.normal(
        0, 0.02, (10, 2)
    ).astype(np.float32)
    emb_b = np.tile(np.array([0.0, 1.0], dtype=np.float32), (10, 1)) + rng.normal(
        0, 0.02, (10, 2)
    ).astype(np.float32)
    emb = np.vstack([emb_a, emb_b])
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    labels = ["a"] * 10 + ["b"] * 10
    ids = list(range(1, 21))
    cv = stratified_kfold_cv({"toy": emb}, labels, ids, ["a", "b"], n_folds=5, seed=42)
    assert cv["toy"]["mAP_mean"] == pytest.approx(1.0)
    assert cv["toy"]["hit@1_mean"] == pytest.approx(1.0)
