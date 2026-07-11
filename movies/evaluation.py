# evaluation.py

import time
from collections import defaultdict

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

from .models import EvaluationMetric, Movie, Rating, RecommendationLog
from .tensor_recommender import TensorRecommender
from .recommender import ContentBasedRecommender
from django.db.models import Count, Max


class RecommenderEvaluator:
    def __init__(self):
        self.metrics = {}

    def calculate_rmse(self, recommender_type, user=None):
        logs = RecommendationLog.objects.filter(
            recommender_type=recommender_type,
            was_rated=True,
            actual_rating__isnull=False,
        )
        if user:
            logs = logs.filter(user=user)
        if not logs.exists():
            return None

        predictions = []
        actuals = []
        for log in logs:
            if log.predicted_rating:
                predictions.append(log.predicted_rating)
                actuals.append(log.actual_rating)

        if len(predictions) == 0:
            return None

        return float(np.sqrt(mean_squared_error(actuals, predictions)))

    def calculate_mae(self, recommender_type, user=None):
        logs = RecommendationLog.objects.filter(
            recommender_type=recommender_type,
            was_rated=True,
            actual_rating__isnull=False,
        )
        if user:
            logs = logs.filter(user=user)
        if not logs.exists():
            return None

        predictions = []
        actuals = []
        for log in logs:
            if log.predicted_rating:
                predictions.append(log.predicted_rating)
                actuals.append(log.actual_rating)

        if len(predictions) == 0:
            return None

        return float(mean_absolute_error(actuals, predictions))

    def calculate_precision_at_k(self, recommender_type, k=10, user=None):
        logs = RecommendationLog.objects.filter(
            recommender_type=recommender_type,
            was_rated=True,
        )
        if user:
            logs = logs.filter(user=user)

        user_logs = defaultdict(list)
        for log in logs:
            user_logs[log.user_id].append(log)

        precisions = []
        for _, user_log_list in user_logs.items():
            user_log_list.sort(key=lambda x: x.timestamp)
            top_k = user_log_list[:k]
            relevant = sum(1 for log in top_k if log.actual_rating >= 4.0)
            precisions.append(relevant / len(top_k) if top_k else 0)

        return float(np.mean(precisions)) if precisions else 0.0

    def calculate_recall_at_k(self, recommender_type, k=10, user=None):
        logs = RecommendationLog.objects.filter(
            recommender_type=recommender_type,
            was_rated=True,
        )
        if user:
            logs = logs.filter(user=user)

        user_logs = defaultdict(list)
        for log in logs:
            user_logs[log.user_id].append(log)

        recalls = []
        for user_id, user_log_list in user_logs.items():
            user_log_list.sort(key=lambda x: x.timestamp)
            top_k = user_log_list[:k]

            all_relevant = Rating.objects.filter(
                user_id=user_id,
                rating__gte=4.0,
            ).count()

            if all_relevant > 0:
                found_relevant = sum(1 for log in top_k if log.actual_rating >= 4.0)
                recalls.append(min(found_relevant / all_relevant, 1.0))

        return float(np.mean(recalls)) if recalls else 0.0

    def calculate_hit_rate(self, recommender_type, user=None):
        logs = RecommendationLog.objects.filter(recommender_type=recommender_type)
        if user:
            logs = logs.filter(user=user)

        total = logs.count()
        if total == 0:
            return 0.0

        clicked = logs.filter(was_clicked=True).count()
        return float(clicked / total)

    def calculate_coverage(self, recommender_type):
        total_movies = Movie.objects.count()
        if total_movies == 0:
            return 0.0
        recommended_movies = (
            RecommendationLog.objects.filter(recommender_type=recommender_type)
            .values('movie')
            .distinct()
            .count()
        )
        return float(recommended_movies / total_movies)

    def calculate_diversity(self, recommender_type):
        logs = RecommendationLog.objects.filter(recommender_type=recommender_type).select_related('movie')
        content_rec = ContentBasedRecommender()
        _ = content_rec  # évite warnings unused

        movie_genres = {}
        for log in logs:
            movie_genres[log.movie.id] = set(log.movie.get_genre_list())

        if len(movie_genres) < 2:
            return 0.0

        diversities = []
        movie_ids = list(movie_genres.keys())
        for i in range(len(movie_ids)):
            for j in range(i + 1, len(movie_ids)):
                gi = movie_genres[movie_ids[i]]
                gj = movie_genres[movie_ids[j]]
                if len(gi.union(gj)) > 0:
                    jaccard = 1 - (len(gi.intersection(gj)) / len(gi.union(gj)))
                    diversities.append(jaccard)

        return float(np.mean(diversities)) if diversities else 0.0
    def calculate_ndcg_at_k(self, recommender_type, k=10, user=None):
        """
        Calcule le NDCG@K (Normalized Discounted Cumulative Gain).
        Évalue la qualité du classement des recommandations.
        """
        logs = RecommendationLog.objects.filter(
            recommender_type=recommender_type, 
            was_rated=True
        )
        if user:
            logs = logs.filter(user=user)

        user_logs = defaultdict(list)
        for log in logs:
            user_logs[log.user_id].append(log)

        ndcgs = []
        for user_id, user_log_list in user_logs.items():
            # Trier par ordre de recommandation (les premiers recommandés en premier)
            user_log_list.sort(key=lambda x: x.timestamp)
            top_k = user_log_list[:k]
            
            # Pertinence binaire : 1 si l'utilisateur a aimé (note >= 4.0), sinon 0
            relevances = [1.0 if log.actual_rating >= 4.0 else 0.0 for log in top_k]
            
            # Calcul du DCG (Discounted Cumulative Gain)
            dcg = 0.0
            for i, rel in enumerate(relevances):
                dcg += rel / np.log2(i + 2) # i+2 car l'index commence à 0
                
            # Calcul du IDCG (Ideal DCG)
            all_relevant_count = Rating.objects.filter(user_id=user_id, rating__gte=4.0).count()
            ideal_rels = [1.0] * min(all_relevant_count, k)
            idcg = 0.0
            for i, rel in enumerate(ideal_rels):
                idcg += rel / np.log2(i + 2)
                
            if idcg > 0:
                ndcgs.append(dcg / idcg)
            else:
                ndcgs.append(0.0)
                
        return float(np.mean(ndcgs)) if ndcgs else 0.0

    def evaluate_all(self, user=None, save=True):
        recommender_types = ['content', 'collaborative', 'popularity', 'hybrid']
        results = {}

        for rec_type in recommender_types:
            results[rec_type] = {
                'rmse': self.calculate_rmse(rec_type, user),
                'mae': self.calculate_mae(rec_type, user),
                'precision_at_5': self.calculate_precision_at_k(rec_type, k=5, user=user),
                'precision_at_10': self.calculate_precision_at_k(rec_type, k=10, user=user),
                'recall_at_5': self.calculate_recall_at_k(rec_type, k=5, user=user),
                'recall_at_10': self.calculate_recall_at_k(rec_type, k=10, user=user),
                'hit_rate': self.calculate_hit_rate(rec_type, user=user),
                'coverage': self.calculate_coverage(rec_type),
                'diversity': self.calculate_diversity(rec_type),
                'ndcg_at_10': self.calculate_ndcg_at_k(rec_type, k=10, user=user),
            }

            if save:
                self._save_metrics(rec_type, results[rec_type], user)
            results['ndcg_at_10_content'] = self.calculate_ndcg_at_k('content', k=10,user=user)
            results['ndcg_at_10_collaboratif'] = self.calculate_ndcg_at_k('collaboratif', k=10, user=user)
            results['ndcg_at_10_hybrid'] = self.calculate_ndcg_at_k('hybrid', k=10, user=user)
            results['ndcg_at_10_tensor'] = self.calculate_ndcg_at_k('tensor', k=10, user=user)
        return results

    def _save_metrics(self, recommender_type, metrics, user):
        for metric_name, value in metrics.items():
            if value is None:
                continue

            k_value = None
            if '@' in metric_name:
                parts = metric_name.split('@')
                metric_name = parts[0] + '@K'
                try:
                    k_value = int(parts[1])
                except Exception:
                    k_value = None

            EvaluationMetric.objects.create(
                recommender_type=recommender_type,
                user=user,
                metric_name=metric_name,
                metric_value=value,
                k_value=k_value,
            )

    def get_comparison_table(self):
        latest_metrics = (
            EvaluationMetric.objects.values('recommender_type', 'metric_name', 'k_value')
            .annotate(latest_date=Max('calculated_at'))
        )

        comparison = {}
        for item in latest_metrics:
            metric = EvaluationMetric.objects.filter(
                recommender_type=item['recommender_type'],
                metric_name=item['metric_name'],
                k_value=item['k_value'],
                calculated_at=item['latest_date'],
            ).first()

            if not metric:
                continue

            key = f"{item['metric_name']}" + (f"@{item['k_value']}" if item['k_value'] else "")
            comparison.setdefault(key, {})
            comparison[key][item['recommender_type']] = metric.metric_value

        return comparison


def analyze_sparsity():
    n_users = Rating.objects.values('user').distinct().count()
    n_movies = Movie.objects.count()
    n_ratings = Rating.objects.count()

    total_possible = n_users * n_movies
    sparsity_ratio = 1 - (n_ratings / total_possible) if total_possible > 0 else 0

    user_activity = Rating.objects.values('user').annotate(count=Count('id')).order_by('-count')
    ratings_per_user = [u['count'] for u in user_activity]

    ratings_per_movie = list(
        Rating.objects.values('movie').annotate(count=Count('id')).order_by('-count')
        .values_list('count', flat=True)
    )

    avg_ratings_per_user = float(np.mean(ratings_per_user)) if ratings_per_user else 0.0
    median_ratings_per_user = float(np.median(ratings_per_user)) if ratings_per_user else 0.0

    avg_ratings_per_movie = float(np.mean(ratings_per_movie)) if ratings_per_movie else 0.0
    median_ratings_per_movie = float(np.median(ratings_per_movie)) if ratings_per_movie else 0.0

    very_active_users = sum(1 for x in ratings_per_user if x > avg_ratings_per_user * 2) if ratings_per_user else 0
    inactive_users = sum(1 for x in ratings_per_user if x == 1) if ratings_per_user else 0

    popular_movies = sum(1 for x in ratings_per_movie if x > avg_ratings_per_movie * 2) if ratings_per_movie else 0
    unpopular_movies = sum(1 for x in ratings_per_movie if x == 1) if ratings_per_movie else 0

    return {
        'n_users': n_users,
        'n_movies': n_movies,
        'n_ratings': n_ratings,
        'total_possible': total_possible,
        'sparsity_ratio': sparsity_ratio,
        'sparsity_percentage': round(sparsity_ratio * 100, 4),
        'density_percentage': round((1 - sparsity_ratio) * 100, 4),
        'avg_ratings_per_user': round(avg_ratings_per_user, 2),
        'median_ratings_per_user': median_ratings_per_user,
        'max_ratings_per_user': max(ratings_per_user) if ratings_per_user else 0,
        'min_ratings_per_user': min(ratings_per_user) if ratings_per_user else 0,
        'very_active_users': very_active_users,
        'inactive_users': inactive_users,
        'avg_ratings_per_movie': round(avg_ratings_per_movie, 2),
        'median_ratings_per_movie': median_ratings_per_movie,
        'max_ratings_per_movie': max(ratings_per_movie) if ratings_per_movie else 0,
        'min_ratings_per_movie': min(ratings_per_movie) if ratings_per_movie else 0,
        'popular_movies': popular_movies,
        'unpopular_movies': unpopular_movies,
        'user_activity_distribution': ratings_per_user[:50],
        'movie_popularity_distribution': ratings_per_movie[:50],
    }


def analyze_tensor_rank_impact(user, ranks=(1, 2, 3, 5, 8, 10), n_recommendations=10):
    """Impact du rang tensoriel (CP/PARAFAC) pour un utilisateur."""

    user_ratings = Rating.objects.filter(user=user).count()
    if user_ratings < 3:
        return {'error': f'Utilisateur a seulement {user_ratings} ratings (minimum 3 requis)'}

    results = []

    for rank in ranks:
        start_time = time.time()
        try:
            rec = TensorRecommender()
            rec.decompose_parafac(rank=rank)

            recommendations = rec.get_recommendations(user, n_recommendations)
            compute_time = time.time() - start_time

            if recommendations:
                scores = [r['predicted_rating'] for r in recommendations]
                avg_predicted_rating = sum(scores) / len(scores)
                diversity = len(set(r.get('context') for r in recommendations))
                variance = float(np.var(scores)) if len(scores) > 1 else 0.0

                results.append({
                    'rank': rank,
                    'n_recommendations': len(recommendations),
                    'avg_predicted_rating': round(avg_predicted_rating, 3),
                    'diversity': diversity,
                    'variance': round(variance, 4),
                    'compute_time_ms': round(compute_time * 1000, 2),
                    # Sérialisation-safe pour template/JSON (pas d'objets Django type Movie)
                    'recommendations': [
                        {
                            'movie_id': r['movie'].id,
                            'predicted_rating': r['predicted_rating'],
                            'method': r.get('method'),
                            'context': r.get('context'),
                        }
                        for r in recommendations[:5]
                    ],
                })
            else:
                results.append({
                    'rank': rank,
                    'n_recommendations': 0,
                    'avg_predicted_rating': 0,
                    'diversity': 0,
                    'variance': 0,
                    'compute_time_ms': round(compute_time * 1000, 2),
                    'recommendations': [],
                })

        except Exception as e:
            results.append({
                'rank': rank,
                'error': str(e),
                'compute_time_ms': 0,
            })

    if len(results) > 1 and not any('error' in r for r in results):
        best_rank = max(results, key=lambda x: x.get('avg_predicted_rating', 0))

        variance_improvement = []
        for i in range(1, len(results)):
            prev = results[i - 1]
            curr = results[i]
            improvement = prev['variance'] - curr['variance']
            variance_improvement.append({
                'from_rank': prev['rank'],
                'to_rank': curr['rank'],
                'variance_reduction': round(improvement, 4),
            })

        analysis = {
            'best_rank': best_rank['rank'],
            'best_avg_rating': best_rank.get('avg_predicted_rating', 0),
            'variance_analysis': variance_improvement,
            'recommendation': (
                f"Rang optimal: {best_rank['rank']} "
                f"(score moyen: {best_rank.get('avg_predicted_rating', 0)})"
            ),
        }
    else:
        analysis = {'error': 'Impossible de déterminer le meilleur rang'}

    return {
        'results': results,
        'analysis': analysis,
        'user_ratings_count': user_ratings,
    }


# Gardé minimal pour ne pas casser l’app si non utilisé par /tensor-rank/
# (peut être restauré plus tard depuis l’ancienne version si nécessaire)

def evaluate_matrix_vs_tensor(user, n_recommendations=10, k_values=(5, 10)):
    """Comparaison Matrice (SVD via CF) vs Tensorielle (CP/Parafac)."""
    from .compare_matrix_tensor_impl import evaluate_matrix_vs_tensor_operation
    return evaluate_matrix_vs_tensor_operation(user, n_recommendations=n_recommendations, k_values=tuple(k_values))

    def calculate_ndcg_at_k(self, recommender_type, k=10, user=None):
        logs = RecommendationLog.objects.filter(
            recommender_type=recommender_type, was_rated=True,
        )
        if user:
            logs = logs.filter(user=user)

        user_logs = defaultdict(list)
        for log in logs:
            user_logs[log.user_id].append(log)

        ndcgs = []
        for user_id, user_log_list in user_logs.items():
            # Trier par ordre de recommandation (timestamp)
            user_log_list.sort(key=lambda x: x.timestamp)
            top_k = user_log_list[:k]
            
            # Pertinence binaire (1 si note >= 4.0, sinon 0)
            relevances = [1.0 if log.actual_rating >= 4.0 else 0.0 for log in top_k]
            
            # Calcul du DCG (Discounted Cumulative Gain)
            dcg = 0.0
            for i, rel in enumerate(relevances):
                dcg += rel / np.log2(i + 2) # i+2 car le rang commence à 1
                
            # Calcul du IDCG (Ideal DCG)
            all_relevant_count = Rating.objects.filter(user_id=user_id, rating__gte=4.0).count()
            ideal_rels = [1.0] * min(all_relevant_count, k)
            idcg = 0.0
            for i, rel in enumerate(ideal_rels):
                idcg += rel / np.log2(i + 2)
                
            if idcg > 0:
                ndcgs.append(dcg / idcg)
            else:
                ndcgs.append(0.0)
                
        return float(np.mean(ndcgs)) if ndcgs else 0.0