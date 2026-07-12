import os
import django

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "monProjet1.settings")
django.setup()

from movies.models import Movie, Rating
from django.contrib.auth.models import User
import random

# Charger tous les films une seule fois
all_movie_ids = list(Movie.objects.values_list("id", flat=True))

# Nombre minimum et maximum de ratings par utilisateur
MIN_RATINGS = 20
MAX_RATINGS = 100

for i in range(1, 611):

    try:
        user = User.objects.get(username=f"movielens_user_{i}")
    except User.DoesNotExist:
        print(f"Utilisateur testuser_{i} introuvable")
        continue

    # Nombre de ratings souhaité pour cet utilisateur
    target = random.randint(MIN_RATINGS, MAX_RATINGS)

    # Films déjà notés
    rated_movie_ids = set(
        Rating.objects.filter(user=user).values_list("movie_id", flat=True)
    )

    current = len(rated_movie_ids)

    if current >= target:
        print(f"{user.username} : {current} ratings (objectif {target})")
        continue

    missing = target - current

    # Films encore jamais notés
    available_movie_ids = list(set(all_movie_ids) - rated_movie_ids)

    if len(available_movie_ids) < missing:
        missing = len(available_movie_ids)

    # Sélection aléatoire des films
    selected_ids = random.sample(available_movie_ids, missing)

    ratings = []

    for movie_id in selected_ids:
        ratings.append(
            Rating(
                user=user,
                movie_id=movie_id,
                rating=random.choice([1.0, 2.0, 3.0, 4.0, 4.5, 5.0])
            )
        )

    Rating.objects.bulk_create(ratings)

    print(
        f"{user.username} : {current} -> {current + missing} ratings (objectif {target})"
    )

print("Terminé.")