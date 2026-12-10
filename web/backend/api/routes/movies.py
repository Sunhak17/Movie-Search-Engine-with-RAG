from fastapi import APIRouter, Depends, HTTPException

from web.backend.api.dependencies import get_plots
from web.backend.schemas import MoviePlot
from web.backend.services.movie_service import get_plot

router = APIRouter(tags=['movies'])


@router.get('/movie/{movie_id}', response_model=MoviePlot)
def movie_plot(movie_id: str, plots=Depends(get_plots)):
    plot = get_plot(plots, movie_id)
    if plot is None:
        raise HTTPException(404, 'Movie not found.')
    return {'movie_id': movie_id, 'plot': plot}
