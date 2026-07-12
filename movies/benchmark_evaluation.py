import os
import sys
import django
import pandas as pd
import numpy as np

# 1. CONFIGURATION DJANGO
# IMPORTANT : Vérifiez dans votre fichier 'manage.py' le nom exact de votre projet 
# et remplacez 'MovieRecommander.settings' si nécessaire.
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'movierecommender.settings') 
django.setup()

from movies.models import Rating, Movie
from movies.recommender import HybridRecommender, ContentBasedRecommender, CollaborativeFilteringRecommender
from movies.tensor_recommender import TensorRecommender

# --- FONCTIONS DE MÉTRIQUES ---
def dcg_at_k(ranked_items, test_set, k):
    ranked_items = ranked_items[:k]
    dcg = sum(1.0 / np.log2(i + 2) for i, item in enumerate(ranked_items) if item in test_set)
    return dcg

def idcg_at_k(test_set_size, k):
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(test_set_size, k)))
    return idcg

def ndcg_at_k(ranked_items, test_set, k):
    dcg = dcg_at_k(ranked_items, test_set, k)
    idcg = idcg_at_k(len(test_set), k)
    return dcg / idcg if idcg > 0 else 0.0

def recall_at_k(ranked_items, test_set, k):
    hits = len(set(ranked_items[:k]).intersection(test_set))
    return hits / len(test_set) if len(test_set) > 0 else 0.0

# --- MOTEUR D'ÉVALUATION ---
def evaluate_model(model, user_id, test_set, k_values):
    # Création d'un faux objet utilisateur pour l'interface du modèle
    class FakeUser:
        def __init__(self, uid): self.id = uid
    user_obj = FakeUser(user_id)
    
    max_k = max(k_values)
    try:
        # On demande plus de recommandations pour être sûr d'avoir assez de données
        recs = model.get_recommendations(user_obj, n_recommendations=max_k * 2)
    except Exception:
        return None
        
    # Récupération des IDs des films recommandés
    ranked_items = [r['movie'].id for r in recs] 
    
    results = {}
    for k in k_values:
        results[f'Recall@{k}'] = recall_at_k(ranked_items, test_set, k)
        results[f'NDCG@{k}'] = ndcg_at_k(ranked_items, test_set, k)
    return results

def run_academic_benchmark(k_values=[5, 10, 20]):
    print("🚀 Démarrage du benchmark académique (Offline Evaluation)...")
    
    # 1. Charger les données
    print("Chargement des notes...")
    ratings = list(Rating.objects.all().values('user_id', 'movie_id', 'rating'))
    df = pd.DataFrame(ratings)
    
    if df.empty:
        print("❌ Aucune note trouvée dans la base de données.")
        return

    # On ne garde que les films "aimés" (rating >= 4.0) pour le test (Standard MovieLens)
    df_relevant = df[df['rating'] >= 4.0]
    
    # 2. Initialiser les modèles
    models = {
        'Hybride (CP+CF+CB)': HybridRecommender(),
        'Tenseur (CP PARAFAC)': TensorRecommender(),
        'Content-Based': ContentBasedRecommender(),
        'Collaboratif': CollaborativeFilteringRecommender()
           }
    
    # Structure pour stocker les résultats par modèle
    all_results = {name: {f'Recall@{k}': [] for k in k_values} for name in models.keys()}
    for name in models.keys():
        all_results[name].update({f'NDCG@{k}': [] for k in k_values})

    # 3. Évaluation Leave-One-Out / Split par utilisateur
    print("Évaluation utilisateur par utilisateur (Cela peut prendre quelques minutes)...\n")
    users_evaluated = 0
    
    for user_id, user_df in df_relevant.groupby('user_id'):
        if len(user_df) < 2:
            continue # Il faut au moins 2 films aimés pour faire un split
            
        # Split 80% Train / 20% Test
        test_set = set(user_df.sample(frac=0.2, random_state=42)['movie_id'].tolist())
        if not test_set: continue
            
        users_evaluated += 1
        if users_evaluated % 50 == 0:
            print(f"  -> {users_evaluated} utilisateurs évalués...")
            
        # Tester chaque modèle
        for model_name, model in models.items():
            res = evaluate_model(model, user_id, test_set, k_values)
            if res:
                for k in k_values:
                    all_results[model_name][f'Recall@{k}'].append(res[f'Recall@{k}'])
                    all_results[model_name][f'NDCG@{k}'].append(res[f'NDCG@{k}'])

    # 4. Affichage des résultats finaux
    print("\n" + "="*60)
    print("🏆 RÉSULTATS DU BENCHMARK ACADÉMIQUE")
    print("="*60)
    print(f"Nombre d'utilisateurs évalués : {users_evaluated}\n")
    
    for model_name, res_dict in all_results.items():
        print(f"📊 Modèle : {model_name}")
        for metric, values in res_dict.items():
            if values:
                print(f"   {metric} : {np.mean(values):.4f}")
        print("-" * 40)

if __name__ == "__main__":
    run_academic_benchmark()