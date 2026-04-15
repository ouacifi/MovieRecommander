import pandas as pd
from django.core.management.base import BaseCommand
from django.contrib.auth.models import User
from movies.models import Movie, Rating
import os

class Command(BaseCommand):
    help = 'Charge le dataset MovieLens'

    def add_arguments(self, parser):
        parser.add_argument('--path', type=str, help='Chemin vers les fichiers MovieLens')
        parser.add_argument('--sample', type=int, default=0, help='Nombre d\'utilisateurs à charger (0 = tous)')

    def handle(self, *args, **options):
        path = options['path'] or 'ml-latest-small'
        sample_size = options['sample']
        
        self.stdout.write(f'Chargement des données depuis {path}...')
        
        movies_file = os.path.join(path, 'movies.csv')
        if os.path.exists(movies_file):
            self.load_movies(movies_file)
        
        ratings_file = os.path.join(path, 'ratings.csv')
        if os.path.exists(ratings_file):
            self.load_ratings(ratings_file, sample_size)
        
        self.stdout.write(self.style.SUCCESS('Chargement terminé !'))
    
    def load_movies(self, filepath):
        self.stdout.write('Chargement des films...')
        movies_df = pd.read_csv(filepath)
        
        created_count = 0
        for _, row in movies_df.iterrows():
            movie, created = Movie.objects.get_or_create(
                movie_id=row['movieId'],
                defaults={
                    'title': row['title'],
                    'genres': row['genres']
                }
            )
            if created:
                created_count += 1
        
        self.stdout.write(f'{created_count} films créés')
    
    def load_ratings(self, filepath, sample_size):
        self.stdout.write('Chargement des ratings...')
        ratings_df = pd.read_csv(filepath)
        
        if sample_size > 0:
            unique_users = ratings_df['userId'].unique()
            selected_users = unique_users[:sample_size]
            ratings_df = ratings_df[ratings_df['userId'].isin(selected_users)]
        
        unique_users = ratings_df['userId'].unique()
        for user_id in unique_users:
            User.objects.get_or_create(
                username=f'movielens_user_{user_id}',
                defaults={'password': 'temp12345'}
            )
        
        created_count = 0
        for _, row in ratings_df.iterrows():
            try:
                user = User.objects.get(username=f'movielens_user_{row["userId"]}')
                movie = Movie.objects.get(movie_id=row['movieId'])
                
                rating, created = Rating.objects.get_or_create(
                    user=user,
                    movie=movie,
                    defaults={'rating': row['rating']}
                )
                if created:
                    created_count += 1
            except (User.DoesNotExist, Movie.DoesNotExist):
                continue
        
        self.stdout.write(f'{created_count} ratings créés')