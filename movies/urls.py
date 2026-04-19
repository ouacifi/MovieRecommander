# movies/urls.py - CORRIGÉ

from django.urls import path
from . import views

urlpatterns = [
    # Public
    path('', views.movie_list, name='movie_list'),
    path('movie/<int:movie_id>/', views.movie_detail, name='movie_detail'),
    path('movie/<int:movie_id>/rate/', views.rate_movie, name='rate_movie'),
    
    # Onboarding & Recommendations
    path('onboarding/', views.onboarding, name='onboarding'),
    path('recommendations/', views.recommendations, name='recommendations'),
    path('api/log-click/<int:log_id>/', views.log_recommendation_click, name='log_click'),
    
    # Admin personnalisé - CHANGÉ de 'admin/' à 'dashboard-admin/'
    path('dashboard-admin/', views.admin_dashboard, name='admin_dashboard'),
    path('dashboard-admin/users/', views.user_management, name='user_management'),
    path('dashboard-admin/users/create/', views.user_create, name='user_create'),
    path('dashboard-admin/users/<int:user_id>/edit/', views.user_edit, name='user_edit'),
    path('dashboard-admin/users/<int:user_id>/delete/', views.user_delete, name='user_delete'),
    
    # Evaluation
    path('evaluation/', views.evaluation_dashboard, name='evaluation_dashboard'),
    path('evaluation/run/', views.run_evaluation, name='run_evaluation'),
    path('evaluation/my-stats/', views.user_stats, name='user_stats'),

    # Dans movies/urls.py, tensor recommenders are now handled in a different way:
     path('tensor/', views.tensor_recommendations, name='tensor_recommendations'),

    # API pour récupérer les images TMDB à la demande (optionnel, peut être utilisé pour pré-charger ou récupérer à la volée)
    path('api/movie/<int:movie_id>/image/', views.fetch_movie_image, name='movie_image'),

    # Analyse de sparsité de la matrice utilisateur-item
    path('sparsity/', views.sparsity_analysis, name='sparsity_analysis'),
]