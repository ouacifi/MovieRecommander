# movies/tensor_recommender.py

import numpy as np
import pandas as pd
from django.db.models import Avg
from movies.models import Movie, Rating, RecommendationLog
import tensorly as tl
from tensorly.decomposition import parafac, tucker, non_negative_parafac

class TensorRecommender:
    """
    Recommandation basée sur la décomposition tensorielle (PARAFAC/Tucker)
    Tenseur 3D: Utilisateurs × Films × Temps
    """
    
    def __init__(self):
        self.tensor = None
        self.factors = None
        self.user_ids = None
        self.movie_ids = None
        self.time_bins = None
        self._build_tensor()
    
    def _build_tensor(self):
        """Construit le tenseur 3D à partir des données"""
        ratings = Rating.objects.all().values(
            'user_id', 'movie_id', 'rating', 'timestamp'
        )
        
        if len(ratings) < 10:
            return
        
        df = pd.DataFrame(ratings)
        
        # Créer des bins temporels (par exemple: matin, après-midi, soir, nuit)
        df['hour'] = pd.to_datetime(df['timestamp']).dt.hour
        df['time_bin'] = pd.cut(df['hour'], bins=[0, 6, 12, 18, 24], labels=[0, 1, 2, 3])
        
        # Mapper les IDs en indices
        self.user_ids = sorted(df['user_id'].unique())
        self.movie_ids = sorted(df['movie_id'].unique())
        self.time_bins = [0, 1, 2, 3]
        
        user_map = {uid: i for i, uid in enumerate(self.user_ids)}
        movie_map = {mid: i for i, mid in enumerate(self.movie_ids)}
        
        # Construire le tenseur
        n_users = len(self.user_ids)
        n_movies = len(self.movie_ids)
        n_times = len(self.time_bins)
        
        self.tensor = np.zeros((n_users, n_movies, n_times))
        
        for _, row in df.iterrows():
            u = user_map.get(row['user_id'])
            m = movie_map.get(row['movie_id'])
            t = int(row['time_bin']) if pd.notna(row['time_bin']) else 0
            
            if u is not None and m is not None:
                # Moyenne si plusieurs ratings
                self.tensor[u, m, t] = row['rating']
        
        print(f"Tenseur construit: {self.tensor.shape}")
    
    def decompose_parafac(self, rank=10):
        """
        Décomposition PARAFAC (CP) du tenseur
        rank = nombre de composantes latentes
        """
        if self.tensor is None or np.sum(self.tensor) == 0:
            return None
        
        # Décomposition PARAFAC
        weights, factors = parafac(
            self.tensor, 
            rank=rank, 
            init='random',
            tol=1e-6,
            n_iter_max=1000
        )
        
        self.factors = {
            'weights': weights,
            'users': factors[0],      # (n_users, rank)
            'movies': factors[1],     # (n_movies, rank)
            'time': factors[2]        # (n_times, rank)
        }
        
        return self.factors
    
    def decompose_tucker(self, ranks=[10, 10, 3]):
        """
        Décomposition Tucker (HOSVD)
        ranks = [user_rank, movie_rank, time_rank]
        """
        if self.tensor is None or np.sum(self.tensor) == 0:
            return None
        
        core, factors = tucker(
            self.tensor,
            ranks=ranks,
            init='random',
            tol=1e-5
        )
        
        self.factors = {
            'core': core,
            'users': factors[0],
            'movies': factors[1],
            'time': factors[2]
        }
        
        return self.factors
    
    def predict_rating(self, user_id, movie_id, time_bin=1):
        """
        Prédit un rating pour un utilisateur, film et contexte temporel donné
        """
        if self.factors is None:
            return 3.5  # Valeur par défaut
        
        # Trouver les indices
        try:
            u_idx = self.user_ids.index(user_id)
            m_idx = self.movie_ids.index(movie_id)
            t_idx = time_bin
        except ValueError:
            return 3.5  # Utilisateur ou film inconnu
        
        # Reconstruction du rating (PARAFAC)
        if 'weights' in self.factors:
            pred = np.sum(
                self.factors['weights'] * 
                self.factors['users'][u_idx, :] *
                self.factors['movies'][m_idx, :] *
                self.factors['time'][t_idx, :]
            )
        else:
            # Tucker
            pred = np.tensordot(
                self.factors['core'],
                self.factors['users'][u_idx, :],
                axes=([0], [0])
            )
            pred = np.tensordot(pred, self.factors['movies'][m_idx, :], axes=([0], [0]))
            pred = np.tensordot(pred, self.factors['time'][t_idx, :], axes=([0], [0]))
        
        # Normaliser entre 1 et 5
        return max(1.0, min(5.0, pred))
    
    def get_recommendations(self, user, n_recommendations=10, current_hour=None):
        """
        Génère des recommandations pour un utilisateur à un moment donné
        """
        if current_hour is None:
            import datetime
            current_hour = datetime.datetime.now().hour
        
        # Déterminer le bin temporel actuel
        time_bin = 0
        if 6 <= current_hour < 12:
            time_bin = 1
        elif 12 <= current_hour < 18:
            time_bin = 2
        elif 18 <= current_hour < 24:
            time_bin = 3
        
        # Films déjà notés par l'utilisateur
        rated_movies = set(Rating.objects.filter(user=user).values_list('movie_id', flat=True))
        
        # Prédire pour tous les films non notés
        predictions = []
        for movie_id in self.movie_ids:
            if movie_id not in rated_movies:
                pred = self.predict_rating(user.id, movie_id, time_bin)
                predictions.append((movie_id, pred))
        
        # Trier et retourner les meilleurs
        predictions.sort(key=lambda x: x[1], reverse=True)
        top_predictions = predictions[:n_recommendations]
        
        recommendations = []
        for movie_id, pred_rating in top_predictions:
            try:
                movie = Movie.objects.get(movie_id=movie_id)  # ← Utilise movie_id (ID MovieLens)
                recommendations.append({
                    'movie': movie,
                    'predicted_rating': pred_rating,
                    'score': pred_rating / 5.0,
                    'method': f'tensor_parafac_t{time_bin}',
                    'context': f'Contexte temporel: {time_bin}'
                })
            except Movie.DoesNotExist:
                continue
        
        return recommendations


class TensorRecommenderAdvanced(TensorRecommender):
    """
    Version avancée avec contexte supplémentaire (genres, jours de semaine)
    Tenseur 4D: Utilisateurs × Films × Temps × Genres
    """
    
    def _build_tensor_4d(self):
        """Construit un tenseur 4D avec plus de contexte"""
        ratings = Rating.objects.all().select_related('movie').values(
            'user_id', 'movie_id', 'rating', 'timestamp', 'movie__genres'
        )
        
        df = pd.DataFrame(ratings)
        
        # Extraire le genre principal
        df['main_genre'] = df['movie__genres'].apply(
            lambda x: x.split('|')[0] if x else 'Unknown'
        )
        
        # Bin temporel
        df['hour'] = pd.to_datetime(df['timestamp']).dt.hour
        df['time_bin'] = pd.cut(df['hour'], bins=[0, 6, 12, 18, 24], labels=[0, 1, 2, 3])
        
        # Mapper en indices
        unique_genres = sorted(df['main_genre'].unique())
        genre_map = {g: i for i, g in enumerate(unique_genres)}
        
        self.user_ids = sorted(df['user_id'].unique())
        self.movie_ids = sorted(df['movie_id'].unique())
        self.time_bins = [0, 1, 2, 3]
        self.genres = unique_genres
        
        n_u, n_m, n_t, n_g = len(self.user_ids), len(self.movie_ids), 4, len(unique_genres)
        
        self.tensor = np.zeros((n_u, n_m, n_t, n_g))
        
        user_map = {uid: i for i, uid in enumerate(self.user_ids)}
        movie_map = {mid: i for i, mid in enumerate(self.movie_ids)}
        
        for _, row in df.iterrows():
            u = user_map.get(row['user_id'])
            m = movie_map.get(row['movie_id'])
            t = int(row['time_bin']) if pd.notna(row['time_bin']) else 0
            g = genre_map.get(row['main_genre'], 0)
            
            if u is not None and m is not None:
                self.tensor[u, m, t, g] = row['rating']
        
        print(f"Tenseur 4D construit: {self.tensor.shape}")