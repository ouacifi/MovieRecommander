# recommender.py
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from scipy.sparse.linalg import svds
from collections import defaultdict
from django.db.models import Avg, Count  
from .models import Movie, Rating, RecommendationLog ,EvaluationMetric



class ContentBasedRecommender:
    def __init__(self):
        self.tfidf_matrix = None
        self.cosine_sim = None
        self.movies_df = None
        self._build_model()
    
    def _build_model(self):
        movies = Movie.objects.all().values('id', 'movie_id', 'title', 'genres')
        self.movies_df = pd.DataFrame(movies)
        
        if len(self.movies_df) > 0:
            tfidf = TfidfVectorizer(stop_words='english')
            self.tfidf_matrix = tfidf.fit_transform(self.movies_df['genres'].fillna(''))
            self.cosine_sim = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)
    
    def get_recommendations(self, user, n_recommendations=10):
        user_ratings = Rating.objects.filter(user=user).select_related('movie')
        
        if not user_ratings.exists():
            return self._get_popular_recommendations(n_recommendations)
        
        # Films déjà notés
        rated_movie_ids = [r.movie.id for r in user_ratings]
        
        # Calculer le profil utilisateur basé sur les genres aimés
        liked_movies = [r.movie for r in user_ratings if r.rating >= 4.0]
        
        if not liked_movies:
            liked_movies = [r.movie for r in user_ratings.order_by('-rating')[:5]]
        
        scores = defaultdict(float)
        
        for liked_movie in liked_movies:
            idx = self.movies_df[self.movies_df['id'] == liked_movie.id].index
            if len(idx) > 0:
                sim_scores = list(enumerate(self.cosine_sim[idx[0]]))
                sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
                
                for i, score in sim_scores[1:]:  # Exclure le film lui-même
                    movie_id = self.movies_df.iloc[i]['id']
                    if movie_id not in rated_movie_ids:
                        scores[movie_id] += score * 1.5  # Boost pour les films bien notés
        
        # Trier et retourner les meilleurs
        recommended_ids = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n_recommendations]
        
        recommendations = []
        for movie_id, score in recommended_ids:
            try:
                movie = Movie.objects.get(id=movie_id)
                recommendations.append({
                    'movie': movie,
                    'predicted_rating': min(5.0, 3.0 + score * 2),  # Convertir score en rating prédit
                    'score': score,
                    'method': 'content'
                })
            except Movie.DoesNotExist:
                continue
        
        return recommendations
    
    def _get_popular_recommendations(self, n):
        popular = Movie.objects.filter(
            rating__isnull=False
        ).annotate(
            avg_rating=Avg('rating__rating'),
            count=Count('rating')
        ).filter(count__gte=50).order_by('-avg_rating')[:n]
        
        return [{'movie': m, 'predicted_rating': m.avg_rating, 'score': m.avg_rating/5, 'method': 'popularity'} 
                for m in popular]


class CollaborativeFilteringRecommender:
    def __init__(self):
        self.user_item_matrix = None
        self.user_ids = None
        self.movie_ids = None
        self.user_factors = None
        self.item_factors = None
        self._build_model()
    
    def _build_model(self):
        ratings = Rating.objects.all().values('user_id', 'movie_id', 'rating')
        if len(ratings) < 10:
            return
        
        df = pd.DataFrame(ratings)
        self.user_item_matrix = df.pivot(index='user_id', columns='movie_id', values='rating').fillna(0)
        self.user_ids = self.user_item_matrix.index.tolist()
        self.movie_ids = self.user_item_matrix.columns.tolist()
        
        # SVD pour réduction de dimension
        if len(self.user_ids) > 2 and len(self.movie_ids) > 2:
            try:
                U, sigma, Vt = svds(self.user_item_matrix.values, k=min(50, min(len(self.user_ids), len(self.movie_ids))-1))
                sigma = np.diag(sigma)
                self.user_factors = U
                self.item_factors = Vt.T
            except:
                pass
    
    def get_recommendations(self, user, n_recommendations=10):
        if self.user_factors is None or user.id not in self.user_ids:
            return self._get_fallback_recommendations(user, n_recommendations)
        
        user_idx = self.user_ids.index(user.id)
        user_vector = self.user_factors[user_idx]
        
        # Prédire les ratings pour tous les films
        predicted_ratings = np.dot(user_vector, self.item_factors.T)
        
        # Films déjà notés
        rated_movies = set(Rating.objects.filter(user=user).values_list('movie_id', flat=True))
        
        # Créer les recommandations
        movie_scores = []
        for i, movie_id in enumerate(self.movie_ids):
            if movie_id not in rated_movies:
                movie_scores.append((movie_id, predicted_ratings[i]))
        
        movie_scores.sort(key=lambda x: x[1], reverse=True)
        top_movies = movie_scores[:n_recommendations]
        
        recommendations = []
        for movie_id, pred_rating in top_movies:
            try:
                movie = Movie.objects.get(movie_id=movie_id)
                # Normaliser le rating prédit entre 1 et 5
                normalized_rating = max(1.0, min(5.0, 3.0 + pred_rating))
                recommendations.append({
                    'movie': movie,
                    'predicted_rating': normalized_rating,
                    'score': normalized_rating / 5.0,
                    'method': 'collaborative'
                })
            except Movie.DoesNotExist:
                continue
        
        return recommendations
    
    def _get_fallback_recommendations(self, user, n):
        # Retourner les films populaires si pas assez de données
        from django.db.models import Avg, Count
        popular = Movie.objects.filter(
            rating__isnull=False
        ).annotate(
            avg_rating=Avg('rating__rating'),
            count=Count('rating')
        ).filter(count__gte=20).order_by('-avg_rating')[:n]
        
        return [{'movie': m, 'predicted_rating': m.avg_rating, 'score': m.avg_rating/5, 'method': 'popularity_fallback'} 
                for m in popular]

'''
class PopularityRecommender:
    def get_recommendations(self, user, n_recommendations=10):
        from django.db.models import Avg, Count
        
        # Films les mieux notés avec au moins 50 ratings
        popular = Movie.objects.filter(
            rating__isnull=False
        ).annotate(
            avg_rating=Avg('rating__rating'),
            rating_count=Count('rating')
        ).filter(rating_count__gte=50).order_by('-avg_rating')[:n_recommendations]
        
        recommendations = []
        for movie in popular:
            recommendations.append({
                'movie': movie,
                'predicted_rating': movie.avg_rating,
                'score': movie.avg_rating / 5.0,
                'method': 'popularity'
            })
        
        return recommendations

'''
class PopularityRecommender:
    def get_recommendations(self, user, n_recommendations=10):
        from django.db.models import Avg, Count, Value, FloatField
        from django.db.models.functions import Coalesce
        
        # Essayer avec seuil strict
        popular = Movie.objects.filter(
            rating__isnull=False
        ).annotate(
            avg_rating=Avg('rating__rating'),
            rating_count=Count('rating')
        ).filter(rating_count__gte=20).order_by('-avg_rating')[:n_recommendations]
        
        # Fallback 1 : seuil plus bas
        if not popular:
            popular = Movie.objects.filter(
                rating__isnull=False
            ).annotate(
                avg_rating=Avg('rating__rating'),
                rating_count=Count('rating')
            ).filter(rating_count__gte=5).order_by('-avg_rating')[:n_recommendations]
        
        # Fallback 2 : n'importe quel film noté
        if not popular:
            popular = Movie.objects.filter(
                rating__isnull=False
            ).annotate(
                avg_rating=Avg('rating__rating')
            ).order_by('-avg_rating')[:n_recommendations]
        
        # Fallback 3 : tous les films (même sans notes) avec score par défaut
        if not popular:
            popular = Movie.objects.annotate(
                avg_rating=Coalesce(Avg('rating__rating'), Value(3.0))
            ).order_by('-avg_rating')[:n_recommendations]
        
        recommendations = []
        for movie in popular:
            recommendations.append({
                'movie': movie,
                'predicted_rating': getattr(movie, 'avg_rating', 3.0) or 3.0,
                'score': (getattr(movie, 'avg_rating', 3.0) or 3.0) / 5.0,
                'method': 'popularity'
            })
        
        return recommendations
class HybridRecommender:
    def __init__(self):
        self.content_recommender = ContentBasedRecommender()
        self.collaborative_recommender = CollaborativeFilteringRecommender()
        self.popularity_recommender = PopularityRecommender()
    
    def get_recommendations(self, user, n_recommendations=10, weights=None):
        if weights is None:
            weights = {
                'content': 0.4,
                'collaborative': 0.4,
                'popularity': 0.2
            }
        
        # Obtenir les recommandations de chaque système
        content_recs = self.content_recommender.get_recommendations(user, n_recommendations * 2)
        collab_recs = self.collaborative_recommender.get_recommendations(user, n_recommendations * 2)
        pop_recs = self.popularity_recommender.get_recommendations(user, n_recommendations * 2)
        
        # Fusionner les scores
        movie_scores = defaultdict(lambda: {'score': 0, 'count': 0, 'methods': []})
        
        for rec in content_recs:
            movie_id = rec['movie'].id
            movie_scores[movie_id]['score'] += rec['score'] * weights['content']
            movie_scores[movie_id]['count'] += 1
            movie_scores[movie_id]['methods'].append('content')
            movie_scores[movie_id]['movie'] = rec['movie']
            movie_scores[movie_id]['predicted_rating'] = rec['predicted_rating']
        
        for rec in collab_recs:
            movie_id = rec['movie'].id
            movie_scores[movie_id]['score'] += rec['score'] * weights['collaborative']
            movie_scores[movie_id]['count'] += 1
            movie_scores[movie_id]['methods'].append('collaborative')
            movie_scores[movie_id]['movie'] = rec['movie']
            movie_scores[movie_id]['predicted_rating'] = rec['predicted_rating']
        
        for rec in pop_recs:
            movie_id = rec['movie'].id
            movie_scores[movie_id]['score'] += rec['score'] * weights['popularity']
            movie_scores[movie_id]['count'] += 1
            movie_scores[movie_id]['methods'].append('popularity')
            movie_scores[movie_id]['movie'] = rec['movie']
            movie_scores[movie_id]['predicted_rating'] = rec['predicted_rating']
        
        # Normaliser par le nombre de méthodes qui ont recommandé ce film
        for movie_id in movie_scores:
            movie_scores[movie_id]['final_score'] = movie_scores[movie_id]['score'] / movie_scores[movie_id]['count']
        
        # Trier et retourner les meilleurs
        sorted_movies = sorted(movie_scores.items(), key=lambda x: x[1]['final_score'], reverse=True)
        
        recommendations = []
        for movie_id, data in sorted_movies[:n_recommendations]:
            recommendations.append({
                'movie': data['movie'],
                'predicted_rating': data['predicted_rating'],
                'score': data['final_score'],
                'method': 'hybrid (' + '+'.join(set(data['methods'])) + ')'
            })
        
        return recommendations
    
    # ============================================
# COLD START - POUR NOUVEAUX UTILISATEURS
# ============================================

class ColdStartRecommender:
    """Gère les nouveaux utilisateurs sans historique"""
    
    def __init__(self):
        self.popularity_rec = PopularityRecommender()
    
    def get_onboarding_recommendations(self, user, n_recommendations=10):
        """
        Films populaires variés pour découvrir les goûts (sans préférences)
        """
        genres = ['Action', 'Comedy', 'Drama', 'Romance', 'Sci-Fi', 'Thriller', 'Animation', 'Adventure']
        recommendations = []
        
        for genre in genres:
            # SEUIL RÉDUIT : 1 au lieu de 100
            movies = Movie.objects.filter(
                genres__contains=genre,
                rating__isnull=False
            ).annotate(
                avg_rating=Avg('rating__rating'),
                count=Count('rating')
            ).filter(count__gte=1).order_by('-avg_rating')[:2]  # ← MODIFIÉ : 1 au lieu de 100
            
            for movie in movies:
                if movie not in [r['movie'] for r in recommendations]:
                    recommendations.append({
                        'movie': movie,
                        'predicted_rating': movie.avg_rating or 3.5,
                        'score': (movie.avg_rating or 3.5) / 5.0,
                        'method': 'onboarding_popular',
                        'reason': f'Populaire en {genre}'
                    })
        
        # Si toujours vide, prendre tous les films
        if not recommendations:
            movies = Movie.objects.all()[:n_recommendations]
            for movie in movies:
                recommendations.append({
                    'movie': movie,
                    'predicted_rating': 3.5,
                    'score': 0.7,
                    'method': 'default',
                    'reason': 'Film disponible'
                })
        
        return recommendations[:n_recommendations]
    
    def get_genre_discovery_recommendations(self, user, selected_genres, n_recommendations=10):
        """
        Basé sur les genres choisis pendant l'onboarding
        """
        recommendations = []
        
        for genre in selected_genres:
            # SEUIL RÉDUIT : 1 au lieu de 50
            movies = Movie.objects.filter(
                genres__contains=genre,
                rating__isnull=False
            ).annotate(
                avg_rating=Avg('rating__rating'),
                count=Count('rating')
            ).filter(count__gte=1).order_by('-avg_rating')[:3]  # ← MODIFIÉ : 1 au lieu de 50
            
            for movie in movies:
                if movie not in [r['movie'] for r in recommendations]:
                    recommendations.append({
                        'movie': movie,
                        'predicted_rating': movie.avg_rating or 3.5,
                        'score': (movie.avg_rating or 3.5) / 5.0,
                        'method': 'genre_preference',
                        'reason': f'Basé sur {genre}'
                    })
        
        # Si pas assez de films avec les genres sélectionnés, compléter avec tous les films
        if len(recommendations) < n_recommendations:
            existing_ids = [r['movie'].id for r in recommendations]
            remaining = Movie.objects.exclude(id__in=existing_ids)[:n_recommendations - len(recommendations)]
            for movie in remaining:
                recommendations.append({
                    'movie': movie,
                    'predicted_rating': 3.5,
                    'score': 0.7,
                    'method': 'filler',
                    'reason': 'Complément'
                })
        
        return recommendations[:n_recommendations]


# ============================================
# MODIFICATION DE HYBRID RECOMMENDER
# ============================================

# AJOUTEZ CETTE MÉTHODE À LA CLASSE HybridRecommender EXISTANTE :
# (Copiez tout le fichier ci-dessous)

class HybridRecommender:
    def __init__(self):
        self.content_recommender = ContentBasedRecommender()
        self.collaborative_recommender = CollaborativeFilteringRecommender()
        self.popularity_recommender = PopularityRecommender()
    
    def get_recommendations(self, user, n_recommendations=10, weights=None):
        if weights is None:
            weights = {
                'content': 0.4,
                'collaborative': 0.4,
                'popularity': 0.2
            }
        
        # Obtenir les recommandations de chaque système
        content_recs = self.content_recommender.get_recommendations(user, n_recommendations * 2)
        collab_recs = self.collaborative_recommender.get_recommendations(user, n_recommendations * 2)
        pop_recs = self.popularity_recommender.get_recommendations(user, n_recommendations * 2)
        
        # Fusionner les scores
        movie_scores = defaultdict(lambda: {'score': 0, 'count': 0, 'methods': []})
        
        for rec in content_recs:
            movie_id = rec['movie'].id
            movie_scores[movie_id]['score'] += rec['score'] * weights['content']
            movie_scores[movie_id]['count'] += 1
            movie_scores[movie_id]['methods'].append('content')
            movie_scores[movie_id]['movie'] = rec['movie']
            movie_scores[movie_id]['predicted_rating'] = rec['predicted_rating']
        
        for rec in collab_recs:
            movie_id = rec['movie'].id
            movie_scores[movie_id]['score'] += rec['score'] * weights['collaborative']
            movie_scores[movie_id]['count'] += 1
            movie_scores[movie_id]['methods'].append('collaborative')
            movie_scores[movie_id]['movie'] = rec['movie']
            movie_scores[movie_id]['predicted_rating'] = rec['predicted_rating']
        
        for rec in pop_recs:
            movie_id = rec['movie'].id
            movie_scores[movie_id]['score'] += rec['score'] * weights['popularity']
            movie_scores[movie_id]['count'] += 1
            movie_scores[movie_id]['methods'].append('popularity')
            movie_scores[movie_id]['movie'] = rec['movie']
            movie_scores[movie_id]['predicted_rating'] = rec['predicted_rating']
        
        # Normaliser par le nombre de méthodes qui ont recommandé ce film
        for movie_id in movie_scores:
            movie_scores[movie_id]['final_score'] = movie_scores[movie_id]['score'] / movie_scores[movie_id]['count']
        
        # Trier et retourner les meilleurs
        sorted_movies = sorted(movie_scores.items(), key=lambda x: x[1]['final_score'], reverse=True)
        
        recommendations = []
        for movie_id, data in sorted_movies[:n_recommendations]:
            recommendations.append({
                'movie': data['movie'],
                'predicted_rating': data['predicted_rating'],
                'score': data['final_score'],
                'method': 'hybrid (' + '+'.join(set(data['methods'])) + ')'
            })
        
        return recommendations
    
    # ============================================
    # MÉTHODE CLÉ POUR NOUVEAUX UTILISATEURS
    # ============================================
    def get_recommendations_for_new_user(self, user, onboarding_data=None, n_recommendations=10):
        """
        Stratégie spéciale pour nouveaux utilisateurs (cold start)
        """
        cold_start = ColdStartRecommender()
        
        if onboarding_data and onboarding_data.get('favorite_genres'):
            # L'utilisateur a sélectionné des genres préférés
            return cold_start.get_genre_discovery_recommendations(
                user, 
                onboarding_data['favorite_genres'], 
                n_recommendations
            )
        else:
            # Aucune info -> films populaires variés
            return cold_start.get_onboarding_recommendations(user, n_recommendations)
        

# ============================================
# RECOMMANDATION TENSORIELLE (OPTIONNELLE )
# ============================================

class TensorRecommender:
    """
    Recommandation tensorielle : User × Movie × Context
    Context = période de la journée simulée (morning, afternoon, evening)
    Décomposition simulée CP via SVD sur unfolding
    """

    def __init__(self, rank=3):
        self.rank = rank
        self.tensor = None
        self.user_ids = []
        self.movie_ids = []
        self.contexts = ['morning', 'afternoon', 'evening']
        self.U = None
        self.M = None
        self.C = None
        self._build_tensor()
        self._factorize()

    def _build_tensor(self):
        ratings = Rating.objects.all().values('user_id', 'movie_id', 'rating')

        self.user_ids = sorted(set(r['user_id'] for r in ratings))
        self.movie_ids = sorted(set(r['movie_id'] for r in ratings))

        u_index = {u: i for i, u in enumerate(self.user_ids)}
        m_index = {m: i for i, m in enumerate(self.movie_ids)}

        self.tensor = np.zeros((len(self.user_ids),
                                len(self.movie_ids),
                                len(self.contexts)))

        for r in ratings:
            ui = u_index[r['user_id']]
            mi = m_index[r['movie_id']]

            # Contexte simulé (important pour ton PFE)
            context_idx = (r['movie_id'] + r['user_id']) % 3
            self.tensor[ui, mi, context_idx] = r['rating']

    def _factorize(self):
        # Unfolding du tensor sur le mode utilisateur
        unfolded = self.tensor.reshape(self.tensor.shape[0], -1)

        U, S, Vt = np.linalg.svd(unfolded, full_matrices=False)
        self.U = U[:, :self.rank]
        core = np.diag(S[:self.rank]) @ Vt[:self.rank, :]

        # Replier pour movie × context
        mc = core.reshape(self.rank, self.tensor.shape[1], self.tensor.shape[2])
        self.M = mc.mean(axis=2).T  # movie factors
        self.C = mc.mean(axis=1).T  # context factors

    def get_recommendations(self, user, n_recommendations=10):
        if user.id not in self.user_ids:
            return []

        u_idx = self.user_ids.index(user.id)
        user_vec = self.U[u_idx]

        scores = []
        for m_idx, movie_id in enumerate(self.movie_ids):
            for c_idx, context in enumerate(self.contexts):
                score = (
                    user_vec @ self.M[m_idx] +
                    user_vec @ self.C[c_idx]
                )
                scores.append((movie_id, score, context))

        # Trier par score
        scores.sort(key=lambda x: x[1], reverse=True)

        # Films déjà notés
        rated = set(Rating.objects.filter(user=user).values_list('movie_id', flat=True))

        recommendations = []
        for movie_id, score, context in scores:
            if movie_id in rated:
                continue
            try:
                movie = Movie.objects.get(movie_id=movie_id)
                recommendations.append({
                    'movie': movie,
                    'predicted_rating': max(1.0, min(5.0, 3.0 + score)),
                    'score': score,
                    'context': context,
                    'method': 'tensor'
                })
                if len(recommendations) >= n_recommendations:
                    break
            except Movie.DoesNotExist:
                continue

        return recommendations