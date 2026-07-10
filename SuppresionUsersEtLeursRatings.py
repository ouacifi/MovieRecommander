import os
import django

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "monProjet1.settings")
django.setup()

from movies.models import Movie, Rating
from django.contrib.auth.models import User
import random

deleted = 0

for i in range(2500, 3000):
    username = f"testuser_{i}"

    try:
        user = User.objects.get(username=username)
        user.delete()   # Les ratings seront supprimés automatiquement
        deleted += 1
    except User.DoesNotExist:
        pass

print(f"{deleted} utilisateurs supprimés.")