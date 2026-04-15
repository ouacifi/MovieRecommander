# models.py
from django.db import models
from django.contrib.auth.models import User

class Movie(models.Model):
    movie_id = models.IntegerField(unique=True)
    title = models.CharField(max_length=255)
    genres = models.CharField(max_length=255)
    
    def __str__(self):
        return self.title
    
    def get_genre_list(self):
        return self.genres.split('|')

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