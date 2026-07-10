# views.py
from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required, user_passes_test
from django.contrib.auth.models import User
from django.contrib import messages
from django.db.models import Avg, Count
from django.http import JsonResponse
from django.core.paginator import Paginator
from movies.models import Movie, Rating, RecommendationLog, EvaluationMetric
from .recommender import ContentBasedRecommender, CollaborativeFilteringRecommender, PopularityRecommender, HybridRecommender
from .evaluation import RecommenderEvaluator
from .forms import UserForm, RatingForm
from .tensor_recommender import TensorRecommender   #, TensorRecommenderWithGenre
from django.http import JsonResponse
from django.views.decorators.http import require_http_methods
from .models import Movie
from .evaluation import analyze_sparsity
from .evaluation import analyze_tensor_rank_impact
from .evaluation import evaluate_matrix_vs_tensor
from django.shortcuts import render
import numpy as np
from django.shortcuts import render
from django.contrib.auth.decorators import login_required
from .evaluation import evaluate_matrix_vs_tensor



@require_http_methods(["GET"])
def fetch_movie_image(request, movie_id):
    """Vue API pour récupérer l'image d'un film spécifique"""
    try:
        movie = Movie.objects.get(id=movie_id)
        # Déclenche la récupération TMDB si nécessaire
        poster_url = movie.get_poster_url()
        
        return JsonResponse({
            'success': True,
            'poster_url': poster_url,
            'has_image': 'tmdb.org' in poster_url
        })
    except Movie.DoesNotExist:
        return JsonResponse({'success': False, 'error': 'Film non trouvé'})
    


def is_admin(user):
    return user.is_staff or user.is_superuser

# Vues publiques
'''def movie_list(request):
    movies = Movie.objects.annotate(
        avg_rating=Avg('rating__rating'),
        rating_count=Count('rating')
    ).order_by('-avg_rating')
    
    paginator = Paginator(movies, 20)
    page = request.GET.get('page')
    movies = paginator.get_page(page)
    
    return render(request, 'movies/movie_list.html', {'movies': movies})
'''
def movie_list(request):
    query = request.GET.get('q', '')

    movies_qs = Movie.objects.annotate(
        avg_rating=Avg('rating__rating'),
        rating_count=Count('rating')
    )

    # 🔍 Si l'utilisateur cherche un film
    if query:
        movies_qs = movies_qs.filter(title__icontains=query)

    movies_qs = movies_qs.order_by('-avg_rating')

    paginator = Paginator(movies_qs, 20)
    page = request.GET.get('page')
    movies = paginator.get_page(page)

    return render(request, 'movies/movie_list.html', {
        'movies': movies,
        'query': query
    })


def movie_detail(request, movie_id):
    movie = get_object_or_404(Movie, id=movie_id)
    ratings = Rating.objects.filter(movie=movie).select_related('user')
    
    user_rating = None
    if request.user.is_authenticated:
        try:
            user_rating = Rating.objects.get(user=request.user, movie=movie)
        except Rating.DoesNotExist:
            pass
    
    context = {
        'movie': movie,
        'ratings': ratings,
        'user_rating': user_rating,
        'avg_rating': ratings.aggregate(Avg('rating'))['rating__avg']
    }
    return render(request, 'movies/movie_detail.html', context)

@login_required
def rate_movie(request, movie_id):
    movie = get_object_or_404(Movie, id=movie_id)
    
    if request.method == 'POST':
        rating_value = float(request.POST.get('rating'))
        
        rating, created = Rating.objects.update_or_create(
            user=request.user,
            movie=movie,
            defaults={'rating': rating_value}
        )
        
        # Mettre à jour les logs de recommandation si c'était une recommandation
        RecommendationLog.objects.filter(
            user=request.user,
            movie=movie,
            was_rated=False
        ).update(was_rated=True, actual_rating=rating_value)
        
        messages.success(request, f'Vous avez noté {movie.title} : {rating_value}/5')
        return redirect('movie_detail', movie_id=movie_id)
    
    return redirect('movie_detail', movie_id=movie_id)


# ============================================
# ONBOARDING - DOIT ÊTRE AVANT RECOMMENDATIONS
# ============================================

@login_required
def onboarding(request):
    """Questionnaire initial pour nouveaux utilisateurs"""
    if request.method == 'POST':
        # Vérifier si c'est le bouton "Ignorer" ou le formulaire normal
        if 'skip' in request.POST:
            # L'utilisateur a cliqué sur "Ignorer cette étape"
            request.session['onboarding_data'] = {}  # Pas de genres préférés
            request.session['onboarding_complete'] = True
            messages.info(request, 'Voici les films les plus populaires.')
            return redirect('recommendations')
        
        # Formulaire normal avec sélection de genres
        favorite_genres = request.POST.getlist('genres')
        
        # Vérifier qu'au moins 3 genres sont sélectionnés
        if len(favorite_genres) < 3:
            messages.error(request, 'Veuillez sélectionner au moins 3 genres.')
            return redirect('onboarding')
        
        request.session['onboarding_data'] = {
            'favorite_genres': favorite_genres
        }
        request.session['onboarding_complete'] = True
        
        messages.success(request, f'Genres enregistrés : {", ".join(favorite_genres)}. Voici vos recommandations !')
        return redirect('recommendations')
    
    # GET : afficher le formulaire
    available_genres = [
        'Action', 'Adventure', 'Animation', 'Children', 'Comedy', 
        'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir',
        'Horror', 'Musical', 'Mystery', 'Romance', 'Sci-Fi', 
        'Thriller', 'War', 'Western'
    ]
    
    return render(request, 'movies/onboarding.html', {
        'genres': available_genres
    })


# ============================================
# RECOMMENDATIONS - APRÈS ONBOARDING
# ============================================

@login_required
def recommendations(request):
    # Vérifier si c'est un nouvel utilisateur (moins de 5 ratings)
    user_rating_count = Rating.objects.filter(user=request.user).count()
    is_new_user = user_rating_count < 5
    
    if is_new_user:
        # Rediriger vers l'onboarding si première visite
        if not request.session.get('onboarding_complete'):
            return redirect('onboarding')
        
        # Utiliser le recommender cold start
        hybrid_rec = HybridRecommender()
        onboarding_data = request.session.get('onboarding_data', {})
        
        # Debug (à supprimer après test)
        print(f"DEBUG - onboarding_data: {onboarding_data}")
        
        all_recommendations = hybrid_rec.get_recommendations_for_new_user(
            request.user, 
            onboarding_data, 
            n_recommendations=10
        )
        
        # Logger les recommandations
        for rec in all_recommendations:
            RecommendationLog.objects.create(
                user=request.user,
                movie=rec['movie'],
                recommender_type='popularity',
                predicted_rating=rec['predicted_rating']
            )
        
        # Message personnalisé selon le cas
        if onboarding_data.get('favorite_genres'):
            message = f"Recommandations basées sur vos préférences : {', '.join(onboarding_data['favorite_genres'])}"
        else:
            message = "Films populaires recommandés pour découvrir vos goûts."
        
        # Générer aussi les recommandations pour les sections séparées
        content_rec = ContentBasedRecommender()
        collab_rec = CollaborativeFilteringRecommender()
        pop_rec = PopularityRecommender()

        content_recs = content_rec.get_recommendations(request.user, 10)
        collab_recs = collab_rec.get_recommendations(request.user, 10)
        pop_recs = pop_rec.get_recommendations(request.user, 10)

        context = {
            'is_new_user': True,
            # Le template utilise hybrid_recommendations (pas recommendations)
            'hybrid_recommendations': all_recommendations,
            'content_recommendations': content_recs,
            'collaborative_recommendations': collab_recs,
            'popularity_recommendations': pop_recs,
            'tensor_recommendations': [],
            'user_rating_count': user_rating_count,
            'message': message,
        }


        
    else:
        # Utilisateur existant -> recommandations personnalisées normales
        content_rec = ContentBasedRecommender()
        collab_rec = CollaborativeFilteringRecommender()
        pop_rec = PopularityRecommender()
        hybrid_rec = HybridRecommender()
        
        content_recs = content_rec.get_recommendations(request.user, 10)
        collab_recs = collab_rec.get_recommendations(request.user, 10)
        pop_recs = pop_rec.get_recommendations(request.user, 10)
        hybrid_recs = hybrid_rec.get_recommendations(request.user, 20)
        

        
        # Logger toutes les recommandations
        for rec in content_recs:
            RecommendationLog.objects.create(
                user=request.user,
                movie=rec['movie'],
                recommender_type='content',
                predicted_rating=rec['predicted_rating']
            )
        for rec in collab_recs:
            RecommendationLog.objects.create(
                user=request.user,
                movie=rec['movie'],
                recommender_type='collaborative',
                predicted_rating=rec['predicted_rating']
            )
        for rec in pop_recs:
            RecommendationLog.objects.create(
                user=request.user,
                movie=rec['movie'],
                recommender_type='popularity',
                predicted_rating=rec['predicted_rating']
            )
        for rec in hybrid_recs:
            RecommendationLog.objects.create(
                user=request.user,
                movie=rec['movie'],
                recommender_type='hybrid',
                predicted_rating=rec['predicted_rating']
            )
        
        context = {
            'is_new_user': False,
            'content_recommendations': content_recs,
            'collaborative_recommendations': collab_recs,
            'popularity_recommendations': pop_recs,
            'hybrid_recommendations': hybrid_recs,
        }
    
    return render(request, 'movies/recommendations.html', context)


@login_required
def log_recommendation_click(request, log_id):
    """API pour logger quand un utilisateur clique sur une recommandation"""
    if request.method == 'POST':
        try:
            log = RecommendationLog.objects.get(id=log_id, user=request.user)
            log.was_clicked = True
            log.save()
            return JsonResponse({'status': 'success'})
        except RecommendationLog.DoesNotExist:
            pass
    return JsonResponse({'status': 'error'})


# ============================================
# ADMIN
# ============================================

@user_passes_test(is_admin)
def admin_dashboard(request):
    stats = {
        'total_users': User.objects.count(),
        'total_movies': Movie.objects.count(),
        'total_ratings': Rating.objects.count(),
        'total_recommendations': RecommendationLog.objects.count(),
    }
    return render(request, 'movies/admin/dashboard.html', {'stats': stats})

@user_passes_test(is_admin)
def user_management(request):
    users = User.objects.all().order_by('-date_joined')
    return render(request, 'movies/admin/user_list.html', {'users': users})

@user_passes_test(is_admin)
def user_create(request):
    if request.method == 'POST':
        form = UserForm(request.POST)
        if form.is_valid():
            user = form.save(commit=False)
            user.set_password(form.cleaned_data['password'])
            user.save()
            messages.success(request, 'Utilisateur créé avec succès')
            return redirect('user_management')
    else:
        form = UserForm()
    
    return render(request, 'movies/admin/user_form.html', {'form': form, 'action': 'Créer'})

@user_passes_test(is_admin)
def user_edit(request, user_id):
    user = get_object_or_404(User, id=user_id)
    
    if request.method == 'POST':
        form = UserForm(request.POST, instance=user)
        if form.is_valid():
            user = form.save(commit=False)
            if form.cleaned_data.get('password'):
                user.set_password(form.cleaned_data['password'])
            user.save()
            messages.success(request, 'Utilisateur modifié avec succès')
            return redirect('user_management')
    else:
        form = UserForm(instance=user)
    
    return render(request, 'movies/admin/user_form.html', {'form': form, 'action': 'Modifier', 'user_obj': user})

@user_passes_test(is_admin)
def user_delete(request, user_id):
    user = get_object_or_404(User, id=user_id)
    
    if request.method == 'POST':
        user.delete()
        messages.success(request, 'Utilisateur supprimé avec succès')
        return redirect('user_management')
    
    return render(request, 'movies/admin/user_confirm_delete.html', {'user_obj': user})


# ============================================
# EVALUATION
# ============================================

@login_required
def evaluation_dashboard(request):
    evaluator = RecommenderEvaluator()
    
    # Calculer les métriques pour l'utilisateur courant
    user_metrics = evaluator.evaluate_all(user=request.user, save=False)
    
    # Obtenir l'historique des métriques globales
    global_metrics = EvaluationMetric.objects.filter(user__isnull=True).order_by('-calculated_at')[:50]
    
    # Tableau comparatif
    comparison = evaluator.get_comparison_table()
    
    context = {
        'user_metrics': user_metrics,
        'global_metrics': global_metrics,
        'comparison_table': comparison,
    }
    
    return render(request, 'movies/evaluation/dashboard.html', context)

@user_passes_test(is_admin)
def run_evaluation(request):
    """Lancer une évaluation complète (admin uniquement)"""
    evaluator = RecommenderEvaluator()
    results = evaluator.evaluate_all(save=True)
    
    messages.success(request, 'Évaluation complète effectuée avec succès')
    return redirect('evaluation_dashboard')

@login_required
def user_stats(request):
    """Statistiques personnelles de l'utilisateur"""
    user_ratings = Rating.objects.filter(user=request.user)
    total_ratings = user_ratings.count()
    avg_rating = user_ratings.aggregate(Avg('rating'))['rating__avg']
    
    # Distribution des genres
    genre_counts = {}
    for rating in user_ratings.select_related('movie'):
        for genre in rating.movie.get_genre_list():
            genre_counts[genre] = genre_counts.get(genre, 0) + 1
    
    # Historique des recommandations
    rec_logs = RecommendationLog.objects.filter(user=request.user).order_by('-timestamp')[:50]
    
    context = {
        'total_ratings': total_ratings,
        'avg_rating': avg_rating,
        'genre_distribution': genre_counts,
        'recommendation_history': rec_logs,
    }
    
    return render(request, 'movies/evaluation/user_stats.html', context)




#decomp tensor et recommandations tensorielles
@login_required
def tensor_recommendations(request):
    user_rating_count = Rating.objects.filter(user=request.user).count()
    is_new_user = user_rating_count < 5
    
    if is_new_user:
        if not request.session.get('onboarding_complete'):
            return redirect('onboarding')
        
        hybrid_rec = HybridRecommender()
        onboarding_data = request.session.get('onboarding_data', {})
        
        all_recommendations = hybrid_rec.get_recommendations_for_new_user(
            request.user, 
            onboarding_data, 
            n_recommendations=10
        )
        
        for rec in all_recommendations:
            RecommendationLog.objects.create(
                user=request.user,
                movie=rec['movie'],
                recommender_type='popularity',
                predicted_rating=rec['predicted_rating']
            )
        
        context = {
            'is_new_user': True,
            'recommendations': all_recommendations,
            'user_rating_count': user_rating_count,
            'message': 'Voici des films populaires pour commencer.'
        }
        
    else:
        # Utilisateur existant - tous les systèmes
        content_rec = ContentBasedRecommender()
        collab_rec = CollaborativeFilteringRecommender()
        pop_rec = PopularityRecommender()
        hybrid_rec = HybridRecommender()
        
        # NOUVEAU: Recommandations tensorielles
        tensor_rec = TensorRecommender()
        tensor_rec.decompose_parafac(rank=5)
        tensor_recs = tensor_rec.get_recommendations(request.user, 10)
        
        content_recs = content_rec.get_recommendations(request.user, 10)
        collab_recs = collab_rec.get_recommendations(request.user, 10)
        pop_recs = pop_rec.get_recommendations(request.user, 10)
        hybrid_recs = hybrid_rec.get_recommendations(request.user, 10)
        
        # Logger tous
        for recs, rtype in [(content_recs, 'content'), (collab_recs, 'collaborative'), 
                           (pop_recs, 'popularity'), (hybrid_recs, 'hybrid'),
                           (tensor_recs, 'hybrid')]:
            for rec in recs:
                RecommendationLog.objects.create(
                    user=request.user,
                    movie=rec['movie'],
                    recommender_type=rtype,
                    predicted_rating=rec['predicted_rating']
                )
        
        context = {
            'is_new_user': False,
            'content_recommendations': content_recs,
            'collaborative_recommendations': collab_recs,
            'popularity_recommendations': pop_recs,
            'hybrid_recommendations': hybrid_recs,
            'tensor_recommendations': tensor_recs,  # NOUVEAU
        }
    
    return render(request, 'movies/recommendations.html', context)

#analyse de sparsité de la matrice utilisateur-item
def sparsity_analysis(request):
    """Vue pour afficher l'analyse de sparsité (PFE)"""
    context = analyze_sparsity()
    return render(request, 'movies/sparsity_analysis.html', context)


# Ajout de vues pour l'analyse de l'impact du rang tensoriel et la comparaison matrice vs tenseur

def tensor_rank_analysis(request):
    """Vue pour l'analyse de l'impact du rang tensoriel"""
    if not request.user.is_authenticated:
        return redirect('login')
    
    # Utiliser l'utilisateur connecté ou un utilisateur avec assez d'historique
    user = request.user
    
    # Paramètres optionnels depuis URL
    ranks = request.GET.get('ranks', '1,2,3,5,8,10')
    rank_list = [int(x) for x in ranks.split(',')]
    
    results = analyze_tensor_rank_impact(user, ranks=rank_list)
    
    return render(request, 'movies/tensor_rank_analysis.html', {
        'results': results,
        'ranks_tested': rank_list,
        'debug': results.get('results')
    })

def matrix_vs_tensor_comparison(request):
    """Vue pour la comparaison Matrice vs Tenseur"""
    if not request.user.is_authenticated:
        return redirect('login')
    
    user = request.user
    
    # Paramètres optionnels
    k_values = request.GET.get('k', '5,10')
    k_list = [int(x) for x in k_values.split(',')]
    
    results = compare_matrix_vs_tensor(user, k_values=k_list)
    
    return render(request, 'movies/matrix_vs_tensor.html', {
        'results': results,
        'k_values': k_list
    })


#dashboard global avec toutes les analyses
# NOTE: cette fonction factice a été supprimée pour éviter tout conflit avec l'analyse Tensor.


def dashboard(request):
    total_movies = Movie.objects.count()

    context = {
        'total_movies': total_movies,
    }
    return render(request, 'dashboard.html', context)

#vue pour la comparaison systématique entre approche matricielle (SVD) et tensorielle (CP)



@login_required
def compare_matrix_vs_tensor(request):
    results = evaluate_matrix_vs_tensor(request.user)

    return render(request, 'movies/matrix_vs_tensor.html', {
        'results': results
    })