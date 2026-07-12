from movies.models import Movie, Rating
from django.contrib.auth.models import User
import random

# Charger tous les films une seule fois
all_movie_ids = list(Movie.objects.values_list("id", flat=True))

for i in range(612, 1801):

    try:
        user = User.objects.get(username=f"testuser_{i}")
    except User.DoesNotExist:
        print(f"Utilisateur testuser_{i} introuvable")
        continue

    # Films déjà notés par cet utilisateur
    rated_movie_ids = set(
        Rating.objects.filter(user=user).values_list("movie_id", flat=True)
    )

    current = len(rated_movie_ids)

    # S'il possède déjà 30 notes, on passe au suivant
    if current >= 30:
        print(f"{user.username} : {current} ratings (OK)")
        continue

    # Nombre de notes à ajouter
    missing = 30 - current

    # Films encore disponibles
    available_movie_ids = list(set(all_movie_ids) - rated_movie_ids)

    # Vérification
    if len(available_movie_ids) < missing:
        print(f"Pas assez de films disponibles pour {user.username}")
        continue

    # Choisir exactement le nombre manquant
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

    print(f"{user.username} : {current} -> {current + missing} ratings")

print("Terminé.")