// movies/static/movies/js/movie_loader.js

document.addEventListener('DOMContentLoaded', function() {
    console.log('🎬 Movie loader initialized');
    
    // Trouver toutes les cartes avec data-movie-id (toutes sections confondues)
    document.querySelectorAll('.movie-card[data-movie-id]').forEach(card => {
        const movieId = card.dataset.movieId;
        const img = card.querySelector('.movie-poster-img');
        
        if (!img) {
            console.log(`❌ Pas d'image pour film ${movieId}`);
            return;
        }
        
        // Si c'est déjà TMDB, skip
        if (img.src.includes('tmdb.org')) {
            console.log(`✅ Film ${movieId} déjà OK`);
            img.classList.add('loaded');
            return;
        }
        
        console.log(`🔄 Chargement image pour film ${movieId}`);
        
        // Appeler l'API
        fetch(`/api/movie/${movieId}/image/`)
            .then(r => {
                if (!r.ok) throw new Error(`HTTP ${r.status}`);
                return r.json();
            })
            .then(data => {
                console.log(`📥 API réponse pour ${movieId}:`, data);
                
                if (data.success && data.has_image) {
                    // Précharger l'image avant de remplacer
                    const tempImg = new Image();
                    tempImg.onload = function() {
                        img.src = data.poster_url;
                        img.classList.add('loaded');
                        
                        // Cacher le loader
                        const loader = card.querySelector('.image-loader');
                        if (loader) loader.style.display = 'none';
                        
                        console.log(`✅ Image chargée pour ${movieId}`);
                    };
                    tempImg.src = data.poster_url;
                } else {
                    console.log(`⚠️ Pas d'image TMDB pour ${movieId}`);
                    img.src = 'https://via.placeholder.com/500x750?text=No+Image';
                }
            })
            .catch(err => {
                console.error(`❌ Erreur fetch pour ${movieId}:`, err);
                img.src = 'https://via.placeholder.com/500x750?text=Error';
            });
    });
});