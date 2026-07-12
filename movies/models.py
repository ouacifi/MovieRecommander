# models.py
from django.db import models
from django.contrib.auth.models import User
from django.db import models
import requests
import re
from django.core.cache import cache



class Movie(models.Model):
    movie_id = models.IntegerField(unique=True)
    title = models.CharField(max_length=255)
    genres = models.CharField(max_length=255)
    tmdb_id = models.IntegerField(null=True, blank=True)  # ← NOUVEAU
    poster_path = models.CharField(max_length=255, null=True, blank=True)  # ← NOUVEAU (stocke juste le chemin)


    TMDB_API_KEY = None
    def __str__(self):
        return self.title
    
    def get_genre_list(self):
        return self.genres.split('|')
    def get_poster_url(self):
        """Retourne l'URL du poster, récupère depuis TMDB si nécessaire"""
        # Si on a déjà le poster_path, on l'utilise
        if self.poster_path:
            return f"https://image.tmdb.org/t/p/w500{self.poster_path}"
        
        # Sinon, on essaie de le récupérer automatiquement (une seule fois)
        if not self.tmdb_id and not self.poster_path:
            self._fetch_from_tmdb()
        
        if self.poster_path:
            return f"https://image.tmdb.org/t/p/w500{self.poster_path}"
        
        # Image par défaut
        return "https://via.placeholder.com/500x750?text=No+Image"
    
    def _fetch_from_tmdb(self):
        """Récupère les données TMDB en arrière-plan"""
        from django.conf import settings
        
        api_key = getattr(settings, 'TMDB_API_KEY', None)
        if not api_key:
            return  # Pas de clé API configurée
        
        # Éviter les appels répétés (cache par titre)
        cache_key = f"tmdb_search_{self.movie_id}"
        if cache.get(cache_key):
            return  # Déjà cherché récemment
        
        try:
            clean_title = self._clean_title(self.title)
            year = self._extract_year(self.title)
            
            url = "https://api.themoviedb.org/3/search/movie"
            params = {
                'api_key': api_key,
                'query': clean_title,
            }
            if year:
                params['year'] = year
            
            response = requests.get(url, params=params, timeout=5)
            data = response.json()
            
            if data.get('results'):
                result = data['results'][0]
                self.tmdb_id = result['id']
                self.poster_path = result.get('poster_path')
                self.save(update_fields=['tmdb_id', 'poster_path'])
                print(f"✓ Image récupérée: {self.title}")
            
            # Marquer comme cherché (cache 1 heure pour éviter les appels répétés)
            cache.set(cache_key, True, 3600)
            
        except Exception as e:
            print(f"✗ Erreur TMDB pour {self.title}: {e}")
            cache.set(cache_key, True, 3600)  # Ne pas réessayer tout de suite
    
    def _clean_title(self, title):
        """Nettoie le titre"""
        return re.sub(r'\s*\(\d{4}\)\s*$', '', title).strip()
    
    def _extract_year(self, title):
        """Extrait l'année"""
        match = re.search(r'\((\d{4})\)', title)
        return int(match.group(1)) if match else None
    def get_backdrop_url(self):
        """Retourne l'URL de l'image de fond"""
        if self.poster_path:  # On peut aussi stocker backdrop_path séparément
            return f"https://image.tmdb.org/t/p/original{self.poster_path}"
        return None
    

class Rating(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    movie = models.ForeignKey(Movie, on_delete=models.CASCADE)
    rating = models.FloatField()
    timestamp = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        unique_together = ('user', 'movie')

class RecommendationLog(models.Model):
    RECOMMENDER_TYPES = [
        ('content', 'Content-Based'),
        ('collaborative', 'Collaborative Filtering'),
        ('popularity', 'Popularity-Based'),
        ('hybrid', 'Hybrid'),
        ('tensor', 'Tensor-Based'),  
    ]
    
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    movie = models.ForeignKey(Movie, on_delete=models.CASCADE)
    recommender_type = models.CharField(max_length=20, choices=RECOMMENDER_TYPES)
    predicted_rating = models.FloatField(null=True, blank=True)
    timestamp = models.DateTimeField(auto_now_add=True)
    was_clicked = models.BooleanField(default=False)
    was_rated = models.BooleanField(default=False)
    actual_rating = models.FloatField(null=True, blank=True)

class EvaluationMetric(models.Model):
    recommender_type = models.CharField(max_length=20, choices=RecommendationLog.RECOMMENDER_TYPES)
    user = models.ForeignKey(User, on_delete=models.CASCADE, null=True, blank=True)
    metric_name = models.CharField(max_length=50)  # RMSE, MAE, Precision@K, Recall@K, etc.
    metric_value = models.FloatField()
    k_value = models.IntegerField(null=True, blank=True)  # Pour Precision@K, Recall@K
    calculated_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        ordering = ['-calculated_at']




    
    