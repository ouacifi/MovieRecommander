# movies/management/commands/fetch_tmdb_images.py

import requests
import time
import re
from django.core.management.base import BaseCommand
from movies.models import Movie

class Command(BaseCommand):
    help = 'Récupère les posters des films depuis TMDB'
    
    def add_arguments(self, parser):
        parser.add_argument('--api-key', required=True, help='Clé API TMDB')
        parser.add_argument('--limit', type=int, default=100, help='Nombre de films à traiter (0 = tous)')
        parser.add_argument('--delay', type=float, default=0.25, help='Délai entre requêtes (secondes)')
    
    def handle(self, *args, **options):
        api_key = options['api_key']
        limit = options['limit']
        delay = options['delay']
        
        # Films sans tmdb_id
        movies = Movie.objects.filter(tmdb_id__isnull=True)
        if limit > 0:
            movies = movies[:limit]
        
        total = movies.count()
        self.stdout.write(self.style.NOTICE(f"Traitement de {total} films..."))
        
        success = 0
        not_found = 0
        errors = 0
        
        for idx, movie in enumerate(movies, 1):
            try:
                # Extraire le titre propre (sans l'année)
                clean_title = self.clean_title(movie.title)
                year = self.extract_year(movie.title)
                
                self.stdout.write(f"[{idx}/{total}] Recherche: {clean_title}")
                
                # Recherche sur TMDB
                search_url = "https://api.themoviedb.org/3/search/movie"
                params = {
                    'api_key': api_key,
                    'query': clean_title,
                }
                if year:
                    params['year'] = year
                
                response = requests.get(search_url, params=params, timeout=10)
                data = response.json()
                
                if data.get('results'):
                    # Prendre le premier résultat
                    result = data['results'][0]
                    movie.tmdb_id = result['id']
                    movie.poster_path = result.get('poster_path')
                    movie.save()
                    
                    success += 1
                    self.stdout.write(self.style.SUCCESS(f"  ✓ Trouvé: {result.get('title')}"))
                else:
                    not_found += 1
                    self.stdout.write(self.style.WARNING(f"  ✗ Non trouvé"))
                
                # Respecter le rate limit
                time.sleep(delay)
                
            except Exception as e:
                errors += 1
                self.stdout.write(self.style.ERROR(f"  ✗ Erreur: {e}"))
                time.sleep(delay)
        
        # Résumé
        self.stdout.write(self.style.NOTICE("\n" + "="*50))
        self.stdout.write(f"Total traités: {total}")
        self.stdout.write(self.style.SUCCESS(f"Succès: {success}"))
        self.stdout.write(self.style.WARNING(f"Non trouvés: {not_found}"))
        self.stdout.write(self.style.ERROR(f"Erreurs: {errors}"))
    
    def clean_title(self, title):
        """Enlève l'année et nettoie le titre"""
        # Enlever (YYYY) à la fin
        return re.sub(r'\s*\(\d{4}\)\s*$', '', title).strip()
    
    def extract_year(self, title):
        """Extrait l'année du titre"""
        match = re.search(r'\((\d{4})\)', title)
        return int(match.group(1)) if match else None