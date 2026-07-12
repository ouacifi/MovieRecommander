from movies.models import Movie, Rating
from django.contrib.auth.models import User
import random

# Paramètres
START_USER = 612
END_USER = 1801          # exclus (créera testuser_12 à testuser_69)
RATINGS_PER_USER = 5

# Charger tous les films une seule fois
movies = list(Movie.objects.all())

if len(movies) < RATINGS_PER_USER:
    raise Exception("Pas assez de films dans la base.")

# -----------------------------
# Création des utilisateurs
# -----------------------------
users_to_create = []

for i in range(START_USER, END_USER):
    users_to_create.append(
        User(username=f"testuser_{i}")
    )

User.objects.bulk_create(users_to_create, ignore_conflicts=True)

# Récupérer les utilisateurs créés
users = list(
    User.objects.filter(
        username__startswith="testuser_"
    )
)

# -----------------------------
# Création des ratings
# -----------------------------
ratings = []

for user in users:

    # Choisir 5 films différents
    selected_movies = random.sample(movies, RATINGS_PER_USER)

    for movie in selected_movies:

        ratings.append(
            Rating(
                user=user,
                movie=movie,
                rating=random.choice([1.0, 2.0, 3.0, 4.0, 4.5, 5.0])
            )
        )

Rating.objects.bulk_create(ratings, ignore_conflicts=True)

print(f"Utilisateurs de test : {len(users)}")
print(f"Ratings créés : {len(ratings)}")
print(f"Nombre total de ratings : {Rating.objects.count()}")

exit()