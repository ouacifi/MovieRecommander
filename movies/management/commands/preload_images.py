from django.core.management.base import BaseCommand
from movies.models import Movie

class Command(BaseCommand):
    help = 'Pré-charge les images TMDB pour tous les films'
    
    def handle(self, *args, **options):
        movies = Movie.objects.filter(poster_path__isnull=True)
        total = movies.count()
        
        self.stdout.write(f"Pré-chargement de {total} films...")
        
        for i, movie in enumerate(movies, 1):
            # Appeler get_poster_url déclenche la récupération auto
            url = movie.get_poster_url()
            self.stdout.write(f"[{i}/{total}] {movie.title}: {'✓' if 'tmdb.org' in url else '✗'}")
        
        self.stdout.write(self.style.SUCCESS("Terminé !"))