"""Honest, disjoint semantic retrieval evaluation with exact IR metrics and bootstrap CIs."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .config import BOOTSTRAP_ITERS, BOOTSTRAP_SEED, EVAL_KS


def _validate_eval_inputs(
    query_emb: np.ndarray,
    gallery_emb: np.ndarray,
    query_labels: list[str],
    gallery_labels: list[str],
    query_ids: list[int],
    gallery_ids: list[int],
) -> None:
    if len(set(query_ids) & set(gallery_ids)) != 0:
        overlap = sorted(set(query_ids) & set(gallery_ids))
        raise ValueError(f"Split leakage detected: overlapping object_ids {overlap[:5]}")
    if query_emb.shape[0] != len(query_labels) or query_emb.shape[0] != len(query_ids):
        raise ValueError("Query embedding row count must match query labels and ids.")
    if gallery_emb.shape[0] != len(gallery_labels) or gallery_emb.shape[0] != len(gallery_ids):
        raise ValueError("Gallery embedding row count must match gallery labels and ids.")
    if query_emb.shape[1] != gallery_emb.shape[1]:
        raise ValueError("Query and gallery embedding dimensions do not match.")
    gallery_label_set = set(gallery_labels)
    for lbl in query_labels:
        if lbl not in gallery_label_set:
            raise ValueError(f"Query label '{lbl}' has zero relevant gallery items.")


def compute_query_metrics(
    ranked_labels: list[str],
    true_label: str,
    ks: tuple[int, ...] = EVAL_KS,
) -> dict[str, float]:
    """Compute exact single-query retrieval metrics given a full ranked gallery label list."""
    n = len(ranked_labels)
    rel = np.asarray([1 if lbl == true_label else 0 for lbl in ranked_labels], dtype=np.int32)
    r_total = int(rel.sum())
    if r_total == 0:
        raise ValueError(f"No relevant items exist in gallery for label '{true_label}'.")

    cumsum = np.cumsum(rel)
    ranks = np.arange(1, n + 1, dtype=np.float64)
    prec_at_r = cumsum / ranks

    ap = float((prec_at_r * rel).sum() / r_total)
    k10 = min(10, n)
    ap_at_10 = float((prec_at_r[:k10] * rel[:k10]).sum() / min(k10, r_total))

    first_rel_indices = np.flatnonzero(rel)
    mrr = float(1.0 / (int(first_rel_indices[0]) + 1))

    discounts = 1.0 / np.log2(ranks + 1.0)
    out: dict[str, float] = {
        "ap": ap,
        "ap@10": ap_at_10,
        "mrr": mrr,
    }
    for k in ks:
        kk = min(k, n)
        hits = int(cumsum[kk - 1])
        out[f"recall@{k}"] = hits / r_total
        out[f"precision@{k}"] = hits / kk
        out[f"hit@{k}"] = 1.0 if hits > 0 else 0.0
        dcg = float((rel[:kk] * discounts[:kk]).sum())
        ideal_hits = min(kk, r_total)
        idcg = float(discounts[:ideal_hits].sum())
        out[f"ndcg@{k}"] = dcg / idcg if idcg > 0 else 0.0
    return out


def random_expected_metrics(
    n_gallery: int,
    relevant_per_class: dict[str, int],
    query_labels: list[str],
    ks: tuple[int, ...] = EVAL_KS,
) -> dict[str, float]:
    """Exact combinatorial expected metrics under uniform random gallery ranking."""
    q_count = len(query_labels)
    totals: dict[str, float] = {"ap": 0.0, "ap@10": 0.0, "mrr": 0.0}
    for k in ks:
        totals[f"recall@{k}"] = 0.0
        totals[f"precision@{k}"] = 0.0
        totals[f"hit@{k}"] = 0.0
        totals[f"ndcg@{k}"] = 0.0

    for lbl in query_labels:
        r = relevant_per_class[lbl]
        # Exact expected AP: sum_{k=1}^N (1/N) * (1 + (r-1)*(k-1)/(N-1)) / k
        if n_gallery > 1:
            e_ap = (
                sum(
                    (1.0 + (r - 1) * (k - 1) / (n_gallery - 1)) / k for k in range(1, n_gallery + 1)
                )
                / n_gallery
            )
            k10 = min(10, n_gallery)
            e_ap10 = (
                sum((1.0 + (r - 1) * (k - 1) / (n_gallery - 1)) / k for k in range(1, k10 + 1))
                * (r / n_gallery)
                / min(k10, r)
            )
        else:
            e_ap = 1.0
            e_ap10 = 1.0

        # Exact expected MRR: sum_{rank=1}^{N-R+1} (1/rank) * P(first rel == rank)
        e_mrr = 0.0
        max_rank = n_gallery - r + 1
        comb_total = math.comb(n_gallery, r)
        for rank in range(1, max_rank + 1):
            p_first = math.comb(n_gallery - rank, r - 1) / comb_total
            e_mrr += p_first / rank

        totals["ap"] += e_ap
        totals["ap@10"] += e_ap10
        totals["mrr"] += e_mrr

        for k in ks:
            kk = min(k, n_gallery)
            totals[f"precision@{k}"] += r / n_gallery
            totals[f"recall@{k}"] += kk / n_gallery
            p_zero = (
                math.comb(n_gallery - r, kk) / math.comb(n_gallery, kk)
                if (n_gallery - r) >= kk
                else 0.0
            )
            totals[f"hit@{k}"] += 1.0 - p_zero
            # E[DCG@k] = (R/N) * sum_{i=1}^k 1/log2(i+1)
            disc_k = sum(1.0 / math.log2(i + 1) for i in range(1, kk + 1))
            idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(kk, r) + 1))
            totals[f"ndcg@{k}"] += ((r / n_gallery) * disc_k / idcg) if idcg > 0 else 0.0

    return {k: round(v / q_count, 4) for k, v in totals.items()}


def _aggregate_metrics(per_query: list[dict[str, float]]) -> dict[str, float]:
    keys = list(per_query[0].keys())
    return {k: round(float(np.mean([q[k] for q in per_query])), 4) for k in keys}


def evaluate_model(
    model_id: str,
    query_emb: np.ndarray,
    gallery_emb: np.ndarray,
    query_labels: list[str],
    gallery_labels: list[str],
    query_ids: list[int],
    gallery_ids: list[int],
    class_order: list[str],
    ks: tuple[int, ...] = EVAL_KS,
) -> dict[str, Any]:
    """Evaluate one embedding model on a strictly disjoint query/gallery split."""
    _validate_eval_inputs(
        query_emb, gallery_emb, query_labels, gallery_labels, query_ids, gallery_ids
    )

    sims = query_emb @ gallery_emb.T  # already L2-normalized
    per_query: list[dict[str, float]] = []
    per_query_records: list[dict[str, Any]] = []
    confusion = {c: {c2: 0 for c2 in class_order} for c in class_order}

    for i, (qid, true_lbl) in enumerate(zip(query_ids, query_labels, strict=True)):
        # Stable deterministic tie-breaking by ascending object_id
        order = sorted(
            range(len(gallery_ids)),
            key=lambda j: (-float(sims[i, j]), gallery_ids[j]),
        )
        ranked_labels = [gallery_labels[j] for j in order]
        qm = compute_query_metrics(ranked_labels, true_lbl, ks=ks)
        per_query.append(qm)
        top1_lbl = ranked_labels[0]
        confusion[true_lbl][top1_lbl] += 1
        per_query_records.append(
            {
                "object_id": qid,
                "true_class": true_lbl,
                "ap": round(qm["ap"], 4),
                "recall@5": round(qm["recall@5"], 4),
                "recall@10": round(qm["recall@10"], 4),
                "hit@1": qm["hit@1"],
                "top5": [
                    {
                        "object_id": gallery_ids[j],
                        "semantic_class": gallery_labels[j],
                        "score": round(float(sims[i, j]), 4),
                    }
                    for j in order[:5]
                ],
            }
        )

    per_class: dict[str, dict[str, float | int]] = {}
    for cls in class_order:
        subset = [m for m, lbl in zip(per_query, query_labels, strict=True) if lbl == cls]
        if not subset:
            continue
        agg = _aggregate_metrics(subset)
        per_class[cls] = {"n_queries": len(subset), **agg}

    summary = _aggregate_metrics(per_query)
    # Also compute readable aliases: mAP == ap, mAP@10 == ap@10
    summary["mAP"] = summary.pop("ap")
    summary["mAP@10"] = summary.pop("ap@10")

    return {
        "model_id": model_id,
        "metrics": summary,
        "per_class": per_class,
        "confusion_top1": confusion,
        "per_query": per_query_records,
        "_raw_per_query": per_query,
    }


def paired_bootstrap_delta(
    metrics_a: list[dict[str, float]],
    metrics_b: list[dict[str, float]],
    metric_keys: tuple[str, ...] = ("ap", "recall@5", "recall@10", "hit@1", "ndcg@10"),
    n_iters: int = BOOTSTRAP_ITERS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, dict[str, float]]:
    """Compute paired query-level mean delta (A - B) and 95% percentile bootstrap CI."""
    if len(metrics_a) != len(metrics_b):
        raise ValueError("Paired bootstrap requires equal query counts.")
    n = len(metrics_a)
    rng = np.random.default_rng(seed)
    idx_matrix = rng.integers(0, n, size=(n_iters, n))
    result: dict[str, dict[str, float]] = {}
    for key in metric_keys:
        out_key = "mAP" if key == "ap" else key
        diffs = np.asarray(
            [a[key] - b[key] for a, b in zip(metrics_a, metrics_b, strict=True)], dtype=np.float64
        )
        boot_means = diffs[idx_matrix].mean(axis=1)
        lo, hi = np.percentile(boot_means, [2.5, 97.5])
        wins = int(np.sum(diffs > 1e-12))
        losses = int(np.sum(diffs < -1e-12))
        ties = n - wins - losses
        result[out_key] = {
            "mean_delta": round(float(diffs.mean()), 4),
            "ci95_low": round(float(lo), 4),
            "ci95_high": round(float(hi), 4),
            "wins": wins,
            "losses": losses,
            "ties": ties,
        }
    return result


def stratified_kfold_cv(
    embeddings_by_model: dict[str, np.ndarray],
    labels: list[str],
    object_ids: list[int],
    class_order: list[str],
    n_folds: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Run deterministic stratified K-fold retrieval CV across all objects as a stability check."""
    rng = np.random.default_rng(seed)
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for cls in class_order:
        idxs = sorted(
            [i for i, lbl in enumerate(labels) if lbl == cls],
            key=lambda i: object_ids[i],
        )
        perm = rng.permutation(idxs).tolist()
        for pos, i in enumerate(perm):
            folds[pos % n_folds].append(i)

    cv_summary: dict[str, Any] = {}
    for model_id, emb in embeddings_by_model.items():
        fold_maps: list[float] = []
        fold_r5: list[float] = []
        fold_r10: list[float] = []
        fold_h1: list[float] = []
        fold_mrr: list[float] = []
        for f in range(n_folds):
            q_idx = sorted(folds[f])
            g_idx = sorted(i for k in range(n_folds) if k != f for i in folds[k])
            res = evaluate_model(
                model_id=model_id,
                query_emb=emb[q_idx],
                gallery_emb=emb[g_idx],
                query_labels=[labels[i] for i in q_idx],
                gallery_labels=[labels[i] for i in g_idx],
                query_ids=[object_ids[i] for i in q_idx],
                gallery_ids=[object_ids[i] for i in g_idx],
                class_order=class_order,
            )
            m = res["metrics"]
            fold_maps.append(m["mAP"])
            fold_r5.append(m["recall@5"])
            fold_r10.append(m["recall@10"])
            fold_h1.append(m["hit@1"])
            fold_mrr.append(m["mrr"])
        cv_summary[model_id] = {
            "n_folds": n_folds,
            "mAP_mean": round(float(np.mean(fold_maps)), 4),
            "mAP_std": round(float(np.std(fold_maps, ddof=1)), 4),
            "recall@5_mean": round(float(np.mean(fold_r5)), 4),
            "recall@10_mean": round(float(np.mean(fold_r10)), 4),
            "hit@1_mean": round(float(np.mean(fold_h1)), 4),
            "hit@1_std": round(float(np.std(fold_h1, ddof=1)), 4),
            "mrr_mean": round(float(np.mean(fold_mrr)), 4),
            "fold_mAPs": fold_maps,
        }
    return cv_summary


def build_evaluation_report(
    *,
    embeddings_by_model: dict[str, np.ndarray],
    object_ids: list[int],
    labels: list[str],
    splits: list[str],
    class_order: list[str],
    object_meta: dict[int, dict[str, Any]],
    model_labels: dict[str, str],
    model_dims: dict[str, int],
    split_seed: int,
    relevance_definition: str,
) -> dict[str, Any]:
    """Build complete reproducible evaluation JSON payload comparing all models."""
    q_idx = [i for i, sp in enumerate(splits) if sp == "query"]
    g_idx = [i for i, sp in enumerate(splits) if sp == "gallery"]
    q_ids = [object_ids[i] for i in q_idx]
    g_ids = [object_ids[i] for i in g_idx]
    q_labels = [labels[i] for i in q_idx]
    g_labels = [labels[i] for i in g_idx]

    rel_per_class = {cls: sum(1 for lbl in g_labels if lbl == cls) for cls in class_order}
    ceilings = {
        f"recall@{k}": round(
            float(np.mean([min(k, rel_per_class[lbl]) / rel_per_class[lbl] for lbl in q_labels])), 4
        )
        for k in EVAL_KS
    }

    random_metrics = random_expected_metrics(
        n_gallery=len(g_ids),
        relevant_per_class=rel_per_class,
        query_labels=q_labels,
        ks=EVAL_KS,
    )
    random_metrics["mAP"] = random_metrics.pop("ap")
    random_metrics["mAP@10"] = random_metrics.pop("ap@10")

    model_results: dict[str, dict[str, Any]] = {}
    raw_per_query: dict[str, list[dict[str, float]]] = {}
    for model_id in ("neural", "color_texture", "color_hist"):
        emb = embeddings_by_model[model_id]
        res = evaluate_model(
            model_id=model_id,
            query_emb=emb[q_idx],
            gallery_emb=emb[g_idx],
            query_labels=q_labels,
            gallery_labels=g_labels,
            query_ids=q_ids,
            gallery_ids=g_ids,
            class_order=class_order,
        )
        raw_per_query[model_id] = res.pop("_raw_per_query")
        res["label"] = model_labels[model_id]
        res["embedding_dim"] = model_dims[model_id]
        model_results[model_id] = res

    comparisons = {
        "neural_vs_color_hist": paired_bootstrap_delta(
            raw_per_query["neural"], raw_per_query["color_hist"]
        ),
        "neural_vs_color_texture": paired_bootstrap_delta(
            raw_per_query["neural"], raw_per_query["color_texture"]
        ),
        "color_texture_vs_color_hist": paired_bootstrap_delta(
            raw_per_query["color_texture"], raw_per_query["color_hist"]
        ),
    }

    # Qualitative examples comparing neural vs color_hist
    n_pq = model_results["neural"]["per_query"]
    c_pq = model_results["color_hist"]["per_query"]
    paired_examples = []
    for n_rec, c_rec in zip(n_pq, c_pq, strict=True):
        qid = n_rec["object_id"]
        delta_ap = round(n_rec["ap"] - c_rec["ap"], 4)
        paired_examples.append(
            {
                "object_id": qid,
                "title": object_meta[qid]["title"],
                "semantic_class": n_rec["true_class"],
                "neural_ap": n_rec["ap"],
                "color_hist_ap": c_rec["ap"],
                "delta_ap": delta_ap,
                "neural_top3": n_rec["top5"][:3],
                "color_hist_top3": c_rec["top5"][:3],
            }
        )
    neural_wins = sorted(paired_examples, key=lambda x: (-x["delta_ap"], x["object_id"]))[:4]
    color_wins_or_hardest = sorted(paired_examples, key=lambda x: (x["delta_ap"], x["object_id"]))[
        :3
    ]

    cv_summary = stratified_kfold_cv(
        embeddings_by_model={
            k: embeddings_by_model[k] for k in ("neural", "color_texture", "color_hist")
        },
        labels=labels,
        object_ids=object_ids,
        class_order=class_order,
        n_folds=5,
        seed=split_seed,
    )

    leaderboard = [
        {
            "model_id": mid,
            "label": model_labels[mid],
            "embedding_dim": model_dims[mid],
            **model_results[mid]["metrics"],
        }
        for mid in ("neural", "color_texture", "color_hist")
    ]
    leaderboard.append(
        {
            "model_id": "random_expected",
            "label": "Analytical uniform random baseline",
            "embedding_dim": 0,
            **random_metrics,
        }
    )

    return {
        "protocol": {
            "primary_split": "deterministic_stratified_disjoint",
            "split_seed": split_seed,
            "n_gallery": len(g_ids),
            "n_queries": len(q_ids),
            "relevant_per_class_in_gallery": rel_per_class,
            "eval_ks": list(EVAL_KS),
            "theoretical_recall_ceilings": ceilings,
            "relevance_definition": relevance_definition,
            "similarity_metric": "cosine_similarity_on_l2_normalized_vectors",
            "tie_breaking": "ascending_object_id",
            "bootstrap_iters": BOOTSTRAP_ITERS,
            "bootstrap_seed": BOOTSTRAP_SEED,
        },
        "leaderboard": leaderboard,
        "random_baseline": random_metrics,
        "models": model_results,
        "paired_bootstrap": comparisons,
        "stratified_5fold_cv": cv_summary,
        "qualitative_examples": {
            "largest_neural_gains": neural_wins,
            "hardest_or_color_favorable": color_wins_or_hardest,
        },
    }
