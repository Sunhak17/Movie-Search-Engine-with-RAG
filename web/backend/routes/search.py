from fastapi import APIRouter, HTTPException, Query, Request

from ..schemas import MoviePlot, SearchResponse, to_movies

router = APIRouter(tags=['search'])


@router.get('/search', response_model=SearchResponse)
def search(request: Request, q: str = Query(..., description='Search words'), k: int = Query(10, ge=1, le=50)):
    if not q.strip():
        raise HTTPException(400, 'Type a query.')
    results = request.app.state.engine.search(q, k=k)
    return {'results': to_movies(results, request.app.state.plots)}


@router.get('/movie/{movie_id}', response_model=MoviePlot)
def movie_plot(request: Request, movie_id: str):
    plots = request.app.state.plots
    if movie_id not in plots.index:
        raise HTTPException(404, 'Movie not found.')
    return {'movie_id': movie_id, 'plot': plots.at[movie_id]}
