from web.backend.services.movie_service import to_movies

def search_text(engine, plots, query, k=10, method='hybrid_rerank'):
    return to_movies(engine.search(query, k=k, method=method), plots)

def search_photo(engine, plots, image, query='', k=10, method='hybrid_rerank'):
    return to_movies(engine.search(query, image=image, k=max(1, min(k, 50)), method=method), plots)

def search_posters(engine, plots, description, k=10):
    return to_movies(engine.search_posters_by_text(description, k=k), plots)
