# evaluation.py
import numpy as np
from django.db.models import Avg
from sklearn.metrics import mean_squared_error, mean_absolute_error
from collections import defaultdict
from .models import Rating, RecommendationLog, EvaluationMetric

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