"""Dense semantic baseline helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from recommender_system.corpus_policy import DEFAULT_DENSE_BATCH_SIZE, DEFAULT_DENSE_MODEL_NAME
from recommender_system.metrics import DEFAULT_TOPK_VALUES, aggregate_metric_rows, compute_binary_ranking_metrics


class DenseBaselineDependencyError(RuntimeError):
    """Raised when dense-baseline runtime dependencies are unavailable."""


@dataclass(frozen=True, slots=True)
class DenseConfig:
    model_name: str = DEFAULT_DENSE_MODEL_NAME
    batch_size: int = DEFAULT_DENSE_BATCH_SIZE
    normalize_embeddings: bool = True
    show_progress_bar: bool = False


def _load_dense_dependencies() -> tuple[Any, Any]:
    try:
        import numpy as np
    except ModuleNotFoundError as exc:
        raise DenseBaselineDependencyError(
            "Dense baseline requires numpy-compatible embedding handling. Missing dependency: "
            f"{exc.name or 'numpy'}. Install the project dependencies and rerun the script."
        ) from exc

    try:
        from sentence_transformers import SentenceTransformer
    except ModuleNotFoundError as exc:
        raise DenseBaselineDependencyError(
            "Dense baseline requires the sentence-transformers stack for corpus encoding. Missing dependency: "
            f"{exc.name or 'sentence-transformers'}. "
            "Install the project dependencies and rerun `python scripts/run_dense_baseline.py`."
        ) from exc

    return np, SentenceTransformer


def _load_numpy_dependency() -> Any:
    try:
        import numpy as np
    except ModuleNotFoundError as exc:
        raise DenseBaselineDependencyError(
            "Dense embedding reuse requires numpy-compatible array handling. Missing dependency: "
            f"{exc.name or 'numpy'}. Install the project dependencies and rerun the script."
        ) from exc

    return np


def compute_corpus_embeddings(
    work_index: dict[str, dict[str, Any]],
    *,
    config: DenseConfig | None = None,
) -> tuple[list[str], Any, dict[str, Any]]:
    effective_config = config or DenseConfig()
    np, SentenceTransformer = _load_dense_dependencies()

    work_ids = sorted(work_index)
    texts = [
        work_index[work_id].get("combined_text")
        or work_index[work_id].get("title_final")
        or ""
        for work_id in work_ids
    ]

    try:
        model = SentenceTransformer(effective_config.model_name)
    except Exception as exc:
        raise DenseBaselineDependencyError(
            f"Failed to load dense model `{effective_config.model_name}`. "
            "Ensure the model can be downloaded or is already cached locally."
        ) from exc

    embeddings = model.encode(
        texts,
        batch_size=effective_config.batch_size,
        show_progress_bar=effective_config.show_progress_bar,
        convert_to_numpy=True,
        normalize_embeddings=effective_config.normalize_embeddings,
    )

    if len(embeddings.shape) != 2:
        raise DenseBaselineDependencyError("Dense model returned embeddings with an unexpected shape.")

    metadata = {
        "model_name": effective_config.model_name,
        "batch_size": effective_config.batch_size,
        "normalize_embeddings": effective_config.normalize_embeddings,
        "document_count": len(work_ids),
        "embedding_dimension": int(embeddings.shape[1]),
    }
    return work_ids, embeddings, metadata


def save_embedding_artifacts(
    work_ids: list[str],
    embeddings: Any,
    metadata: dict[str, Any],
    *,
    matrix_output_path: Path,
    metadata_output_path: Path,
) -> tuple[Path, Path]:
    np = _load_numpy_dependency()

    matrix_output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(matrix_output_path, embeddings)

    metadata_payload = {
        **metadata,
        "embedding_matrix_path": str(matrix_output_path),
        "work_id_to_index": {work_id: index for index, work_id in enumerate(work_ids)},
    }
    metadata_output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_output_path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")
    return matrix_output_path, metadata_output_path


def load_embedding_artifacts(
    *,
    matrix_input_path: Path,
    metadata_input_path: Path,
) -> tuple[list[str], Any, dict[str, Any]]:
    np = _load_numpy_dependency()

    metadata = json.loads(metadata_input_path.read_text(encoding="utf-8"))
    work_id_to_index = metadata.get("work_id_to_index")
    if not isinstance(work_id_to_index, dict) or not work_id_to_index:
        raise DenseBaselineDependencyError(
            f"Embedding metadata is missing `work_id_to_index`: {metadata_input_path}"
        )

    try:
        indexed_work_ids = sorted(
            ((work_id, int(index)) for work_id, index in work_id_to_index.items()),
            key=lambda item: item[1],
        )
    except (TypeError, ValueError) as exc:
        raise DenseBaselineDependencyError(
            f"Embedding metadata contains invalid work-id indices: {metadata_input_path}"
        ) from exc

    work_ids = [work_id for work_id, _index in indexed_work_ids]
    embeddings = np.load(matrix_input_path)
    if len(getattr(embeddings, "shape", ())) != 2:
        raise DenseBaselineDependencyError(
            f"Embedding matrix has an unexpected shape: {matrix_input_path}"
        )
    if embeddings.shape[0] != len(work_ids):
        raise DenseBaselineDependencyError(
            "Embedding matrix row count does not match embedding metadata. "
            f"Matrix rows: {embeddings.shape[0]}, metadata work ids: {len(work_ids)}."
        )

    return work_ids, embeddings, metadata


def score_dense_candidate_ids(
    train_work_ids: list[str],
    candidate_work_ids: list[str],
    *,
    work_id_to_index: dict[str, int],
    embeddings: Any,
) -> tuple[list[tuple[str, float]], bool]:
    np = _load_numpy_dependency()

    train_indices = [work_id_to_index[work_id] for work_id in train_work_ids if work_id in work_id_to_index]
    candidate_id_index_pairs = [
        (work_id, work_id_to_index[work_id]) for work_id in candidate_work_ids if work_id in work_id_to_index
    ]

    zero_profile_vector = False
    if train_indices:
        centroid = embeddings[train_indices].mean(axis=0)
        centroid_norm = float(np.linalg.norm(centroid))
        if centroid_norm > 0.0:
            centroid = centroid / centroid_norm
        else:
            centroid = None
            zero_profile_vector = True
    else:
        centroid = None
        zero_profile_vector = True

    if centroid is None:
        scored_candidates = [(work_id, 0.0) for work_id, _index in candidate_id_index_pairs]
    else:
        candidate_indices = [index for _work_id, index in candidate_id_index_pairs]
        candidate_scores = embeddings[candidate_indices] @ centroid
        scored_candidates = [
            (work_id, float(score))
            for (work_id, _index), score in zip(candidate_id_index_pairs, candidate_scores.tolist(), strict=False)
        ]

    ranked_candidates = sorted(scored_candidates, key=lambda item: (-item[1], item[0]))
    return ranked_candidates, zero_profile_vector


def evaluate_dense_baseline_from_embeddings(
    temporal_instances: list[dict[str, str]],
    work_ids: list[str],
    embeddings: Any,
    *,
    model_name: str,
    ks: tuple[int, ...] = DEFAULT_TOPK_VALUES,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    np = _load_numpy_dependency()

    work_id_to_index = {work_id: index for index, work_id in enumerate(work_ids)}
    metric_rows: list[dict[str, Any]] = []
    zero_profile_vector_instances = 0

    for instance in temporal_instances:
        train_work_ids = json.loads(instance["train_work_ids"])
        candidate_work_ids = json.loads(instance["candidate_work_ids"])
        valid_relevant_work_ids = json.loads(instance["valid_relevant_work_ids"])

        scored_candidates, zero_profile_vector = score_dense_candidate_ids(
            train_work_ids,
            candidate_work_ids,
            work_id_to_index=work_id_to_index,
            embeddings=embeddings,
        )
        if zero_profile_vector:
            zero_profile_vector_instances += 1

        ranked_ids = [work_id for work_id, _score in scored_candidates]

        metrics = compute_binary_ranking_metrics(
            ranked_ids,
            set(valid_relevant_work_ids),
            ks=ks,
            include_mrr=True,
        )
        metric_rows.append(
            {
                "proxy_user_id": instance["proxy_user_id"],
                "proxy_user_name": instance.get("proxy_user_name"),
                "heldout_work_id": instance["heldout_work_id"],
                "train_work_count": int(instance["train_work_count"]),
                "valid_relevant_count": len(valid_relevant_work_ids),
                "candidate_count": len(candidate_work_ids),
                "precision_at_5": metrics["precision_at_5"],
                "precision_at_10": metrics["precision_at_10"],
                "recall_at_5": metrics["recall_at_5"],
                "recall_at_10": metrics["recall_at_10"],
                "ndcg_at_5": metrics["ndcg_at_5"],
                "ndcg_at_10": metrics["ndcg_at_10"],
                "mrr": metrics["mrr"],
                "top_10_recommendation_ids": json.dumps(ranked_ids[:10]),
            }
        )

    aggregate_metric_fields = [
        "precision_at_5",
        "precision_at_10",
        "recall_at_5",
        "recall_at_10",
        "ndcg_at_5",
        "ndcg_at_10",
        "mrr",
    ]
    aggregate_metrics = aggregate_metric_rows(metric_rows, aggregate_metric_fields)
    candidate_counts = [row["candidate_count"] for row in metric_rows]
    summary = {
        "evaluated_instances": len(metric_rows),
        "aggregate_metrics": aggregate_metrics,
        "candidate_count_min": min(candidate_counts) if candidate_counts else 0,
        "candidate_count_max": max(candidate_counts) if candidate_counts else 0,
        "model_name": model_name,
        "precomputed_once": True,
        "temporally_safe_inference": True,
        "zero_profile_vector_instances": zero_profile_vector_instances,
    }
    return metric_rows, summary


def render_dense_report(summary: dict[str, Any], *, title: str) -> str:
    metrics = summary["aggregate_metrics"]
    lines = [
        f"# {title}",
        "",
        f"- Final dataset size used: {summary['evaluated_instances']}",
        f"- Dense model: {summary['model_name']}",
        "- Profile construction: mean centroid of frozen document embeddings from the user's training papers",
        "- Temporal safety: candidate pools come from the frozen split; no future candidates, no held-out paper in the profile, and no citation reranking.",
        "",
        "## Aggregate Metrics",
        "",
        f"- Precision@5: {metrics['precision_at_5']}",
        f"- Precision@10: {metrics['precision_at_10']}",
        f"- Recall@5: {metrics['recall_at_5']}",
        f"- Recall@10: {metrics['recall_at_10']}",
        f"- nDCG@5: {metrics['ndcg_at_5']}",
        f"- nDCG@10: {metrics['ndcg_at_10']}",
        f"- MRR: {metrics['mrr']}",
        "",
        "## Caveats",
        "",
        "- Embeddings are precomputed once with a frozen pretrained encoder, so representation quality is bounded by that encoder.",
        "- The corpus snapshot was built with deterministic `cited_by_count:desc` ordering.",
        "- Relevance is still derived from filtered held-out references rather than explicit user feedback.",
    ]
    return "\n".join(lines)
