# evaluation.py
import numpy as np
from django.db.models import Avg
from sklearn.metrics import mean_squared_error, mean_absolute_error
from collections import defaultdict
from .models import Rating, RecommendationLog, EvaluationMetric
from django.db.models import Count, Avg
from .models import Rating, Movie
#from .recommender import TensorRecommender
import time

class RecommenderEvaluator:
    def __init__(self):
        self.metrics = {}
    
    def calculate_rmse(self, recommender_type, user=None):
        """Root Mean Square Error"""
        logs = RecommendationLog.objects.filter(
            recommender_type=recommender_type,
            was_rated=True,
            actual_rating__isnull=False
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
        
        rmse = np.sqrt(mean_squared_error(actuals, predictions))
        return rmse
    
    def calculate_mae(self, recommender_type, user=None):
        """Mean Absolute Error"""
        logs = RecommendationLog.objects.filter(
            recommender_type=recommender_type,
            was_rated=True,
            actual_rating__isnull=False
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
        
        mae = mean_absolute_error(actuals, predictions)
        return mae
    
    def calculate_precision_at_k(self, recommender_type, k=10, user=None):
        """Precision@K : proportion de recommandations pertinentes dans les top-K"""
        logs = RecommendationLog.objects.filter(
            recommender_type=recommender_type,
            was_rated=True
        )
        
        if user:
            logs = logs.filter(user=user)
        
        # Grouper par utilisateur
        user_logs = defaultdict(list)
        for log in logs:
            user_logs[log.user_id].append(log)
        
        precisions = []
        
        for user_id, user_log_list in user_logs.items():
            # Trier par timestamp pour simuler l'ordre de recommandation
            user_log_list.sort(key=lambda x: x.timestamp)
            
            # Prendre les K premières recommandations
            top_k = user_log_list[:k]
            
            # Compter les pertinentes (rating >= 4)
            relevant = sum(1 for log in top_k if log.actual_rating >= 4.0)
            precision = relevant / len(top_k) if top_k else 0
            precisions.append(precision)
        
        return np.mean(precisions) if precisions else 0
    
    def calculate_recall_at_k(self, recommender_type, k=10, user=None):
        """Recall@K : proportion de films pertinents recommandés"""
        logs = RecommendationLog.objects.filter(
            recommender_type=recommender_type,
            was_rated=True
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
            
            # Tous les films pertinents de l'utilisateur (rating >= 4)
            all_relevant = Rating.objects.filter(
                user_id=user_id, 
                rating__gte=4.0
            ).count()
            
            if all_relevant > 0:
                found_relevant = sum(1 for log in top_k if log.actual_rating >= 4.0)
                recall = found_relevant / all_relevant
                recalls.append(min(recall, 1.0))  # Cap à 1.0
        
        return np.mean(recalls) if recalls else 0
    
    def calculate_hit_rate(self, recommender_type, user=None):
        """Taux de clics sur les recommandations"""
        logs = RecommendationLog.objects.filter(recommender_type=recommender_type)
        
        if user:
            logs = logs.filter(user=user)
        
        total = logs.count()
        if total == 0:
            return 0
        
        clicked = logs.filter(was_clicked=True).count()
        return clicked / total
    
    def calculate_coverage(self, recommender_type):
        """Couverture : pourcentage de films recommandés"""
        from .models import Movie
        
        total_movies = Movie.objects.count()
        recommended_movies = RecommendationLog.objects.filter(
            recommender_type=recommender_type
        ).values('movie').distinct().count()
        
        return recommended_movies / total_movies if total_movies > 0 else 0
    
    def calculate_diversity(self, recommender_type):
        """Diversité : moyenne de la dissimilarité entre paires de recommandations"""
        logs = RecommendationLog.objects.filter(
            recommender_type=recommender_type
        ).select_related('movie')
        
        # Calculer la diversité basée sur les genres
        from .recommender import ContentBasedRecommender
        content_rec = ContentBasedRecommender()
        
        movie_genres = {}
        for log in logs:
            movie_genres[log.movie.id] = set(log.movie.get_genre_list())
        
        if len(movie_genres) < 2:
            return 0
        
        # Calculer la dissimilarité moyenne
        diversities = []
        movie_ids = list(movie_genres.keys())
        
        for i in range(len(movie_ids)):
            for j in range(i+1, len(movie_ids)):
                genres_i = movie_genres[movie_ids[i]]
                genres_j = movie_genres[movie_ids[j]]
                
                # Jaccard distance
                if len(genres_i.union(genres_j)) > 0:
                    jaccard = 1 - len(genres_i.intersection(genres_j)) / len(genres_i.union(genres_j))
                    diversities.append(jaccard)
        
        return np.mean(diversities) if diversities else 0
    
    def evaluate_all(self, user=None, save=True):
        """Calculer toutes les métriques pour tous les systèmes"""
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
                'hit_rate': self.calculate_hit_rate(rec_type, user),
                'coverage': self.calculate_coverage(rec_type),
                'diversity': self.calculate_diversity(rec_type)
            }
            
            if save:
                self._save_metrics(rec_type, results[rec_type], user)
        
        return results
    
    def _save_metrics(self, recommender_type, metrics, user):
        """Sauvegarder les métriques dans la base de données"""
        for metric_name, value in metrics.items():
            if value is not None:
                k_value = None
                if '@' in metric_name:
                    parts = metric_name.split('@')
                    metric_name = parts[0] + '@K'
                    k_value = int(parts[1])
                
                EvaluationMetric.objects.create(
                    recommender_type=recommender_type,
                    user=user,
                    metric_name=metric_name,
                    metric_value=value,
                    k_value=k_value
                )
    
    def get_comparison_table(self):
        """Retourner un tableau comparatif des dernières métriques"""
        from django.db.models import Max
        
        latest_metrics = EvaluationMetric.objects.values(
            'recommender_type', 'metric_name', 'k_value'
        ).annotate(latest_date=Max('calculated_at'))
        
        comparison = {}
        for item in latest_metrics:
            metric = EvaluationMetric.objects.filter(
                recommender_type=item['recommender_type'],
                metric_name=item['metric_name'],
                k_value=item['k_value'],
                calculated_at=item['latest_date']
            ).first()
            
            if metric:
                key = f"{item['metric_name']}" + (f"@{item['k_value']}" if item['k_value'] else "")
                if key not in comparison:
                    comparison[key] = {}
                comparison[key][item['recommender_type']] = metric.metric_value
        
        return comparison
    
    # movies/evaluation.py
    # Analyse de la sparsité de la matrice utilisateur-item
def analyze_sparsity():
    """
    Analyse complète de la sparsité de la matrice utilisateur-item
    Retourne les métriques clés pour le PFE
    """
    # Nombres de base
    n_users = Rating.objects.values('user').distinct().count()
    n_movies = Movie.objects.count()
    n_ratings = Rating.objects.count()
    
    # Matrice complète possible
    total_possible = n_users * n_movies
    
    # Taux de sparsité
    sparsity_ratio = 1 - (n_ratings / total_possible) if total_possible > 0 else 0
    
    # Distribution des ratings par utilisateur
    user_activity = Rating.objects.values('user').annotate(
        count=Count('id')
    ).order_by('-count')
    
    # Statistiques d'activité
    ratings_per_user = [u['count'] for u in user_activity]
    avg_ratings_per_user = np.mean(ratings_per_user) if ratings_per_user else 0
    median_ratings_per_user = np.median(ratings_per_user) if ratings_per_user else 0
    
    # Distribution des ratings par film
    movie_popularity = Rating.objects.values('movie').annotate(
        count=Count('id')
    ).order_by('-count')
    
    ratings_per_movie = [m['count'] for m in movie_popularity]
    avg_ratings_per_movie = np.mean(ratings_per_movie) if ratings_per_movie else 0
    median_ratings_per_movie = np.median(ratings_per_movie) if ratings_per_movie else 0
    
    # Utilisateurs très actifs vs inactifs
    very_active_users = sum(1 for x in ratings_per_user if x > avg_ratings_per_user * 2)
    inactive_users = sum(1 for x in ratings_per_user if x == 1)
    
    # Films populaires vs non notés
    popular_movies = sum(1 for x in ratings_per_movie if x > avg_ratings_per_movie * 2)
    unpopular_movies = sum(1 for x in ratings_per_movie if x == 1)
    
    return {
        'n_users': n_users,
        'n_movies': n_movies,
        'n_ratings': n_ratings,
        'total_possible': total_possible,
        'sparsity_ratio': sparsity_ratio,
        'sparsity_percentage': round(sparsity_ratio * 100, 4),
        'density_percentage': round((1 - sparsity_ratio) * 100, 4),
        
        # Par utilisateur
        'avg_ratings_per_user': round(avg_ratings_per_user, 2),
        'median_ratings_per_user': median_ratings_per_user,
        'max_ratings_per_user': max(ratings_per_user) if ratings_per_user else 0,
        'min_ratings_per_user': min(ratings_per_user) if ratings_per_user else 0,
        'very_active_users': very_active_users,
        'inactive_users': inactive_users,
        
        # Par film
        'avg_ratings_per_movie': round(avg_ratings_per_movie, 2),
        'median_ratings_per_movie': median_ratings_per_movie,
        'max_ratings_per_movie': max(ratings_per_movie) if ratings_per_movie else 0,
        'min_ratings_per_movie': min(ratings_per_movie) if ratings_per_movie else 0,
        'popular_movies': popular_movies,
        'unpopular_movies': unpopular_movies,
        
        # Distributions pour graphiques
        'user_activity_distribution': ratings_per_user[:50],  # Top 50 pour le graphique
        'movie_popularity_distribution': ratings_per_movie[:50],  # Top 50 pour le graphique
    }


# Analyse de l'impact du rang tensoriel

def analyze_tensor_rank_impact(user, ranks=[1, 2, 3, 5, 8, 10], n_recommendations=10):
    """
    Analyse l'impact du rang tensoriel sur les performances (CP decomposition)
    Objectif PFE : Étudier l'impact du rang tensoriel
    """
    from .models import Rating
    
    results = []
    
    # Vérifier que l'utilisateur a assez d'historique
    user_ratings = Rating.objects.filter(user=user).count()
    if user_ratings < 3:
        return {'error': f'Utilisateur a seulement {user_ratings} ratings (minimum 3 requis)'}
    
    for rank in ranks:
        print(f"Testing rank={rank}...")
        
        # Créer recommender avec ce rang spécifique
        start_time = time.time()
        
        try:
            # Modifier temporairement le rang dans TensorRecommender
            rec = TensorRecommender(rank=rank)
            recommendations = rec.get_recommendations(user, n_recommendations)
            
            compute_time = time.time() - start_time
            
            # Calculer métriques de qualité
            if recommendations:
                avg_predicted_rating = sum(r['predicted_rating'] for r in recommendations) / len(recommendations)
                diversity = len(set(r['context'] for r in recommendations if 'context' in r))
                
                # Variance des scores (indicateur de confiance)
                scores = [r['predicted_rating'] for r in recommendations]
                variance = np.var(scores) if len(scores) > 1 else 0
                
                result = {
                    'rank': rank,
                    'n_recommendations': len(recommendations),
                    'avg_predicted_rating': round(avg_predicted_rating, 3),
                    'diversity': diversity,  # Nombre de contextes différents
                    'variance': round(variance, 4),  # Variance des prédictions
                    'compute_time_ms': round(compute_time * 1000, 2),
                    'recommendations': recommendations[:5]  # Pour inspection
                }
            else:
                result = {
                    'rank': rank,
                    'n_recommendations': 0,
                    'avg_predicted_rating': 0,
                    'diversity': 0,
                    'variance': 0,
                    'compute_time_ms': round(compute_time * 1000, 2),
                    'recommendations': []
                }
            
            results.append(result)
            
        except Exception as e:
            results.append({
                'rank': rank,
                'error': str(e),
                'compute_time_ms': 0
            })
    
    # Analyse comparative
    if len(results) > 1 and not any('error' in r for r in results):
        best_rank = max(results, key=lambda x: x['avg_predicted_rating'] if 'avg_predicted_rating' in x else 0)
        
        # Détection du "sweet spot" (diminution des rendements)
        variance_improvement = []
        for i in range(1, len(results)):
            if 'variance' in results[i] and 'variance' in results[i-1]:
                improvement = results[i-1]['variance'] - results[i]['variance']
                variance_improvement.append({
                    'from_rank': results[i-1]['rank'],
                    'to_rank': results[i]['rank'],
                    'variance_reduction': round(improvement, 4)
                })
        
        analysis = {
            'best_rank': best_rank['rank'],
            'best_avg_rating': best_rank.get('avg_predicted_rating', 0),
            'variance_analysis': variance_improvement,
            'recommendation': f"Rang optimal: {best_rank['rank']} "
                            f"(score moyen: {best_rank.get('avg_predicted_rating', 0)})"
        }
    else:
        analysis = {'error': 'Impossible de déterminer le meilleur rang'}
    
    return {
        'results': results,
        'analysis': analysis,
        'user_ratings_count': user_ratings
    }

# Comparaison systématique entre approche matricielle (SVD) et tensorielle (CP)
def evaluate_matrix_vs_tensor(user, n_recommendations=10, k_values=[5, 10]):
    """
    Comparaison systématique: Approche Matricielle (SVD) vs Tensorielle (CP)
    Objectif  : Comparer les performances (Recall@K, NDCG@K)
    """
    from .recommender import CollaborativeFilteringRecommender, TensorRecommender
    from .models import Rating
    # Initialiser résultats
    matrix_time = 0
    matrix_accuracy = 0
    tensor_time = 0
    tensor_accuracy = 0
    # Vérifier historique utilisateur
    user_ratings = Rating.objects.filter(user=user).count()
    if user_ratings < 3:
        return {'error': f'Historique insuffisant: {user_ratings} ratings (min 3)'}
    
    results = {
        'matrix': {
        'speed': matrix_time,
        'accuracy': matrix_accuracy,    },
        'tensor': {
        'speed': tensor_time,
        'accuracy': tensor_accuracy,
    }
}
    
    # === APPROCHE MATRICIELLE (SVD) ===
    print("Évaluation approche matricielle (SVD)...")
    start_time = time.time()
    
    try:
        matrix_rec = CollaborativeFilteringRecommender()
        matrix_recs = matrix_rec.get_recommendations(user, n_recommendations * 2)
        matrix_time = time.time() - start_time
        
        # Calculer métriques matricielles
        matrix_metrics = calculate_detailed_metrics(matrix_recs, user, k_values)
        
        results['matrix'] = {
            'method': 'SVD (Singular Value Decomposition)',
            'n_recommendations': len(matrix_recs),
            'compute_time_ms': round(matrix_time * 1000, 2),
            'avg_predicted_rating': round(
                sum(r['predicted_rating'] for r in matrix_recs) / len(matrix_recs), 3
            ) if matrix_recs else 0,
            'metrics_at_k': matrix_metrics,
            'recommendations_sample': [
                {
                    'title': r['movie'].title,
                    'predicted_rating': r['predicted_rating'],
                    'method': r.get('method', 'collaborative')
                } for r in matrix_recs[:5]
            ]
        }
        
    except Exception as e:
        results['matrix'] = {'error': str(e), 'method': 'SVD'}
    
    # === APPROCHE TENSORIELLE (CP) ===
    print("Évaluation approche tensorielle (CP)...")
    start_time = time.time()
    
    try:
        tensor_rec = TensorRecommender(rank=3)  # Rang par défaut
        tensor_recs = tensor_rec.get_recommendations(user, n_recommendations * 2)
        tensor_time = time.time() - start_time
        
        # Calculer métriques tensorielles
        tensor_metrics = calculate_detailed_metrics(tensor_recs, user, k_values)
        
        results['tensor'] = {
            'method': 'CP (Candecomp/Parafac)',
            'n_recommendations': len(tensor_recs),
            'compute_time_ms': round(tensor_time * 1000, 2),
            'avg_predicted_rating': round(
                sum(r['predicted_rating'] for r in tensor_recs) / len(tensor_recs), 3
            ) if tensor_recs else 0,
            'context_diversity': len(set(
                r.get('context', 'unknown') for r in tensor_recs
            )),
            'metrics_at_k': tensor_metrics,
            'recommendations_sample': [
                {
                    'title': r['movie'].title,
                    'predicted_rating': r['predicted_rating'],
                    'context': r.get('context', 'N/A'),
                    'method': r.get('method', 'tensor')
                } for r in tensor_recs[:5]
            ]
        }
        
    except Exception as e:
        results['tensor'] = {'error': str(e), 'method': 'CP'}
    
    # === ANALYSE COMPARATIVE ===
    if 'error' not in results['matrix'] and 'error' not in results['tensor']:
        
        # Comparaison temps de calcul
        time_diff = results['tensor']['compute_time_ms'] - results['matrix']['compute_time_ms']
        time_winner = 'Matrice' if results['matrix']['compute_time_ms'] < results['tensor']['compute_time_ms'] else 'Tenseur'
        
        # Comparaison qualité (avg rating)
        quality_diff = results['tensor']['avg_predicted_rating'] - results['matrix']['avg_predicted_rating']
        quality_winner = 'Tenseur' if results['tensor']['avg_predicted_rating'] > results['matrix']['avg_predicted_rating'] else 'Matrice'
        
        # Comparaison métriques @K
        k_comparison = {}
        for k in k_values:
            m_recall = results['matrix']['metrics_at_k'].get(f'recall@{k}', 0)
            t_recall = results['tensor']['metrics_at_k'].get(f'recall@{k}', 0)
            
            m_ndcg = results['matrix']['metrics_at_k'].get(f'ndcg@{k}', 0)
            t_ndcg = results['tensor']['metrics_at_k'].get(f'ndcg@{k}', 0)
            
            k_comparison[f'@{k}'] = {
                'recall': {
                    'matrix': round(m_recall, 4),
                    'tensor': round(t_recall, 4),
                    'winner': 'Tenseur' if t_recall > m_recall else 'Matrice' if m_recall > t_recall else 'Égalité',
                    'improvement_pct': round(((t_recall - m_recall) / m_recall * 100) if m_recall > 0 else 0, 2)
                },
                'ndcg': {
                    'matrix': round(m_ndcg, 4),
                    'tensor': round(t_ndcg, 4),
                    'winner': 'Tenseur' if t_ndcg > m_ndcg else 'Matrice' if m_ndcg > t_ndcg else 'Égalité',
                    'improvement_pct': round(((t_ndcg - m_ndcg) / m_ndcg * 100) if m_ndcg > 0 else 0, 2)
                }
            }
        
        results['comparison'] = {
    'speed': {
        'winner': time_winner,
        'difference_ms': round(abs(time_diff), 2),
        'ratio': round(
            max(results['matrix']['compute_time_ms'], results['tensor']['compute_time_ms']) /
            min(results['matrix']['compute_time_ms'], results['tensor']['compute_time_ms']), 2
        )
    },
    'quality': {
        'winner': quality_winner,
        'difference': round(abs(quality_diff), 3),
        'improvement_pct': round(
            (abs(quality_diff) / min(
                results['matrix']['avg_predicted_rating'],
                results['tensor']['avg_predicted_rating']
            ) * 100)
            if min(
                results['matrix']['avg_predicted_rating'],
                results['tensor']['avg_predicted_rating']
            ) > 0 else 0, 2
        )
    },
    'metrics_at_k': k_comparison,
    'overall_winner': None,
}
    results['comparison']['interpretation'] = generate_interpretation(results)
    return results


def calculate_detailed_metrics(recommendations, user, k_values):
    """Calcule les métriques détaillées pour différentes valeurs de K"""
    from .models import Rating
    
    metrics = {}
    
    # Récupérer les vrais ratings de l'utilisateur pour évaluation
    true_ratings = {
        r.movie.id: r.rating 
        for r in Rating.objects.filter(user=user)
    }
    
    if not true_ratings or not recommendations:
        return {f'recall@{k}': 0 for k in k_values}
    
    # Trier par score prédit
    sorted_recs = sorted(recommendations, key=lambda x: x['predicted_rating'], reverse=True)
    
    for k in k_values:
        top_k = sorted_recs[:k]
        
        # Films pertinents (rating réel >= 4)
        relevant_items = set(m for m, r in true_ratings.items() if r >= 4)
        
        # Films recommandés dans top-k
        recommended_items = set(r['movie'].id for r in top_k)
        
        # Recall@K
        if relevant_items:
            recall = len(relevant_items & recommended_items) / len(relevant_items)
        else:
            recall = 0
        
        # NDCG@K simplifié
        dcg = 0
        for i, rec in enumerate(top_k):
            rel = 1 if rec['movie'].id in relevant_items else 0
            dcg += rel / np.log2(i + 2)  # i+2 car log2(1)=0
        
        # IDCG (meilleur cas)
        ideal_rels = [1] * min(len(relevant_items), k)
        idcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(ideal_rels))
        
        ndcg = dcg / idcg if idcg > 0 else 0
        
        metrics[f'recall@{k}'] = round(recall, 4)
        metrics[f'ndcg@{k}'] = round(ndcg, 4)
    
    return metrics


def generate_interpretation(results):
    """Génère une interprétation textuelle de la comparaison"""
    interpretations = []
    
    # Vitesse
    speed = results['comparison']['speed']
    if speed['winner'] == 'Matrice':
        interpretations.append(
            f"L'approche matricielle est {speed['ratio']}× plus rapide "
            f"({speed['difference_ms']}ms de différence)."
        )
    else:
        interpretations.append(
            f"L'approche tensorielle est {speed['ratio']}× plus rapide "
            f"({speed['difference_ms']}ms de différence)."
        )
    
    # Qualité
    quality = results['comparison']['quality']
    interpretations.append(
        f"L'approche {quality['winner']} offre une meilleure qualité "
        f"({quality['improvement_pct']}% d'amélioration)."
    )
    
    # Contexte
    if 'context_diversity' in results['tensor']:
        interpretations.append(
            f"Le tenseur capture {results['tensor']['context_diversity']} "
            f"contextes temporels différents."
        )
    
    return " ".join(interpretations)