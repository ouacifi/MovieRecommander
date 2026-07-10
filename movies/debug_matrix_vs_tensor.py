"""Debug helper for matrix vs tensor recall/ndcg.

Run (in Django context) or temporarily call from the view.
This file is not required by the app.
"""

from typing import List

from .compare_matrix_tensor_impl import _get_user_relevant_movies
from .compare_matrix_tensor_impl import _recall_at_k, _ndcg_at_k
from .recommender import CollaborativeFilteringRecommender
from .tensor_recommender import TensorRecommender
from .models import Rating


def debug_user_matrix_vs_tensor(user, k: int = 10, n_recommendations: int = 10, tensor_rank: int = 5):
    relevant = _get_user_relevant_movies(user, fallback_top_n=5)
    print("DEBUG relevant_movie_ids:", relevant)
    print("DEBUG len(relevant):", len(relevant))
    print("DEBUG user_ratings_count:", Rating.objects.filter(user=user).count())

    matrix_rec = CollaborativeFilteringRecommender()
    matrix_recs = matrix_rec.get_recommendations(user, n_recommendations)
    matrix_ids: List[int] = [r['movie'].movie_id for r in matrix_recs]
    print("DEBUG matrix_recommended_ids:", matrix_ids)

    tensor_rec = TensorRecommender()
    tensor_rec.decompose_parafac(rank=tensor_rank)
    tensor_recs = tensor_rec.get_recommendations(user, n_recommendations)
    tensor_ids: List[int] = [r['movie'].movie_id for r in tensor_recs]
    print("DEBUG tensor_recommended_ids:", tensor_ids)

    hits_m = [mid for mid in matrix_ids[:k] if mid in set(relevant)]
    hits_t = [mid for mid in tensor_ids[:k] if mid in set(relevant)]
    print("DEBUG hits_matrix:", hits_m)
    print("DEBUG hits_tensor:", hits_t)

    recall_m = _recall_at_k(matrix_ids, relevant, k)
    recall_t = _recall_at_k(tensor_ids, relevant, k)
    ndcg_m = _ndcg_at_k(matrix_ids, relevant, k)
    ndcg_t = _ndcg_at_k(tensor_ids, relevant, k)

    print("DEBUG recall_matrix@", k, recall_m)
    print("DEBUG recall_tensor@", k, recall_t)
    print("DEBUG ndcg_matrix@", k, ndcg_m)
    print("DEBUG ndcg_tensor@", k, ndcg_t)

