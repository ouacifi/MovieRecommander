# settings.py (ajouts nécessaires)
INSTALLED_APPS = [
    'django.contrib.admin',
    'django.contrib.auth',
    'django.contrib.contenttypes',
    'django.contrib.sessions',
    'django.contrib.messages',
    'django.contrib.staticfiles',
    'movies.apps.MoviesConfig', # notre application
    'django.contrib.humanize',
]

# Configuration pour le dataset MovieLens
MOVIELENS_PATH = 'D:\\Cours master et enregistrement\\S4\\S4 PFE\\application Django\\App\\ml-latest-small'  # Chemin vers le dataset

# Commandes pour démarrer
"""
1. Créer le projet:
   django-admin startproject movierecommender
   cd movierecommender
   django-admin startapp movies

2. Installer les dépendances:
   pip install django pandas scikit-learn numpy

3. Télécharger MovieLens:
   wget https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
   unzip ml-latest-small.zip

4. Configurer la base de données:
   python manage.py makemigrations
   python manage.py migrate
   python manage.py createsuperuser

5. Charger les données:
   python manage.py load_movielens --path ml-latest-small --sample 100

6. Lancer le serveur:
   python manage.py runserver
"""