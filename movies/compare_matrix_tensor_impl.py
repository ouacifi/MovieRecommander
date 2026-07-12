"""Utilities to compare matrix-based (SVD) and tensor-based (CP/Parafac) recommenders.

This module is introduced to implement `evaluate_matrix_vs_tensor()`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .tensor_recommender import TensorRecommender
from .recommender import ContentBasedRecommender, CollaborativeFilteringRecommender, PopularityRecommender, HybridRecommender
from .models import Movie, Rating, RecommendationLog


@dataclass
class SingleMethodResult:
    compute_time_ms: float
    avg_predicted_rating: float
    n_recommendations: int
    context_diversity: float
    recommendations_sample: List[Dict[str, Any]]


def _get_user_relevant_movies(user, fallback_top_n: int = 5) -> List[int]:
    """Relevant movies for ranking metrics.

    1) Primary: ratings >= 4.0
    2) Fallback: if none, take top-N ratings for that user (to avoid 0 Recall/NDCG everywhere).
    """
    relevant = list(
        Rating.objects.filter(user=user, rating__gte=4.0).values_list('movie_id', flat=True)
    )
    if relevant:
        return relevant

    # Fallback to top-N rated items for the user.
    fallback = list(
        Rating.objects.filter(user=user)
        .order_by('-rating')
        .values_list('movie_id', flat=True)[:fallback_top_n]
    )
    return fallback



def _safe_mean(values: List[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def _diversity_from_context(contexts: Iterable[str]) -> float:
    # simple diversity = #unique contexts / total contexts (bounded [0,1])
    ctx_list = list(contexts)
    if not ctx_list:
        return 0.0
    return min(1.0, len(set(ctx_list)) / len(ctx_list))


def _ndcg_at_k(recommended_movie_ids: List[int], relevant_movie_ids: List[int], k: int) -> float:
    rel_set = set(relevant_movie_ids)
    dcg = 0.0
    for i, mid in enumerate(recommended_movie_ids[:k]):
        if mid in rel_set:
            # binary relevance
            dcg += 1.0 / np.log2(i + 2)
    # ideal DCG
    ideal_hits = min(len(rel_set), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
    if idcg == 0:
        return 0.0
    return float(dcg / idcg)


def _recall_at_k(recommended_movie_ids: List[int], relevant_movie_ids: List[int], k: int) -> float:
    rel_set = set(relevant_movie_ids)
    if not rel_set:
        return 0.0
    hits = sum(1 for mid in recommended_movie_ids[:k] if mid in rel_set)
    return float(hits / len(rel_set))


def evaluate_matrix_vs_tensor_operation(user, k_values=(5, 10), n_recommendations=10, tensor_rank=5):
    """Compute an interpretable comparison for one user.

    - Matrix method: uses CollaborativeFilteringRecommender (SVD-based internal factors).
      If not enough data, the recommender falls back to popularity.
    - Tensor method: uses TensorRecommender (PARAFAC) and uses time-context diversity.
    """

    # Relevant items for recall/ndcg
    relevant_movie_ids = _get_user_relevant_movies(user, fallback_top_n=5)

    user_ratings_count = Rating.objects.filter(user=user).count()

    # -------- MATRIX (SVD baseline via CollaborativeFilteringRecommender) --------
    matrix_start = time.time()
    # use CF recommender
    matrix_rec = CollaborativeFilteringRecommender()
    matrix_recs = matrix_rec.get_recommendations(user, n_recommendations)
    matrix_compute_time_ms = (time.time() - matrix_start) * 1000

    matrix_pred = [r.get('predicted_rating', 0.0) for r in matrix_recs]
    matrix_recommended_ids = [r['movie'].movie_id for r in matrix_recs]
    matrix_contexts = [r.get('context') for r in matrix_recs if r.get('context') is not None]

    matrix_result = SingleMethodResult(
        compute_time_ms=float(matrix_compute_time_ms),
        avg_predicted_rating=_safe_mean(matrix_pred),
        n_recommendations=len(matrix_recs),
        context_diversity=_diversity_from_context(matrix_contexts),
        recommendations_sample=[
            {
                'title': r['movie'].title,
                'predicted_rating': r.get('predicted_rating', 0.0),
            }
            for r in matrix_recs[:5]
        ],
    )

    # -------- TENSOR (CP/Parafac) --------
    tensor_start = time.time()
    tensor_rec = TensorRecommender()
    tensor_rec.decompose_parafac(rank=tensor_rank)
    tensor_recs = tensor_rec.get_recommendations(user, n_recommendations)
    tensor_compute_time_ms = (time.time() - tensor_start) * 1000

    tensor_pred = [r.get('predicted_rating', 0.0) for r in tensor_recs]
    tensor_recommended_ids = [r['movie'].movie_id for r in tensor_recs]
    tensor_contexts = [r.get('context', '') for r in tensor_recs]

    tensor_result = SingleMethodResult(
        compute_time_ms=float(tensor_compute_time_ms),
        avg_predicted_rating=_safe_mean(tensor_pred),
        n_recommendations=len(tensor_recs),
        context_diversity=_diversity_from_context(tensor_contexts),
        recommendations_sample=[
            {
                'title': r['movie'].title,
                'context': r.get('context', ''),
                'predicted_rating': r.get('predicted_rating', 0.0),
            }
            for r in tensor_recs[:5]
        ],
    )

    # -------- Quality comparison @K (single-user) --------
    metrics_at_k: Dict[str, Any] = {}
    improvement_total = 0
    wins = 0

    for k in k_values:
        recall_matrix = _recall_at_k(matrix_recommended_ids, relevant_movie_ids, k)
        recall_tensor = _recall_at_k(tensor_recommended_ids, relevant_movie_ids, k)
        ndcg_matrix = _ndcg_at_k(matrix_recommended_ids, relevant_movie_ids, k)
        ndcg_tensor = _ndcg_at_k(tensor_recommended_ids, relevant_movie_ids, k)

        recall_winner = 'Égalité'
        recall_imp = 0.0
        if recall_tensor > recall_matrix:
            recall_winner = 'Tenseur'
            recall_imp = float((recall_tensor - recall_matrix) * 100)
            wins += 1
        elif recall_matrix > recall_tensor:
            recall_winner = 'Matrice'
            recall_imp = float((recall_matrix - recall_tensor) * 100)

        ndcg_winner = 'Égalité'
        ndcg_imp = 0.0
        if ndcg_tensor > ndcg_matrix:
            ndcg_winner = 'Tenseur'
            ndcg_imp = float((ndcg_tensor - ndcg_matrix) * 100)
            wins += 1
        elif ndcg_matrix > ndcg_tensor:
            ndcg_winner = 'Matrice'
            ndcg_imp = float((ndcg_matrix - ndcg_tensor) * 100)

        metrics_at_k[f'@{k}'] = {
            'recall': {
                'matrix': recall_matrix,
                'tensor': recall_tensor,
                'winner': recall_winner,
                'improvement_pct': round(recall_imp if recall_winner == 'Tenseur' else 0.0, 3),
            },
            'ndcg': {
                'matrix': ndcg_matrix,
                'tensor': ndcg_tensor,
                'winner': ndcg_winner,
                'improvement_pct': round(ndcg_imp if ndcg_winner == 'Tenseur' else 0.0, 3),
            },
        }

    # -------- Global verdict --------
    # Compare avg predicted rating and recall@max_k (approx)
    max_k = max(k_values) if k_values else 10
    recall_matrix_max = _recall_at_k(matrix_recommended_ids, relevant_movie_ids, max_k)
    recall_tensor_max = _recall_at_k(tensor_recommended_ids, relevant_movie_ids, max_k)

    if recall_tensor_max > recall_matrix_max:
        winner = 'Tenseur'
        improvement_pct = float((recall_tensor_max - recall_matrix_max) * 100)
    elif recall_matrix_max > recall_tensor_max:
        winner = 'Matrice'
        improvement_pct = float((recall_matrix_max - recall_tensor_max) * 100)
    else:
        winner = 'Égalité'
        improvement_pct = 0.0

    interpretation = (
        f"Verdict pour l'utilisateur: {winner} (différence recall@{max_k}: {improvement_pct:.2f}%)."
    )

    # Sparsity quick value
    from .evaluation import analyze_sparsity
    spars = analyze_sparsity()

    return {
        'matrix': {
            **matrix_result.__dict__,
            'recommendations_sample': matrix_result.recommendations_sample,
        },
        'tensor': {
            **tensor_result.__dict__,
            'recommendations_sample': tensor_result.recommendations_sample,
        },
        'comparison': {
            'interpretation': interpretation,
            'metrics_at_k': {
                # template expects: for k, metrics in results.comparison.metrics_at_k.items
                k: v
                for k, v in metrics_at_k.items()
            },
            'quality': {
                'winner': winner,
                'improvement_pct': round(improvement_pct, 3),
            },
        },
        'sparsity': spars.get('sparsity_percentage'),
        'user_ratings_count': user_ratings_count,
    }

