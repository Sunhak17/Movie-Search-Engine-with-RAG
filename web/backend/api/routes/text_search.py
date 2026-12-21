from fastapi import APIRouter, Depends, HTTPException, Query

from web.backend.api.dependencies import get_engine, get_plots
from web.backend.schemas import Method, SearchResponse
from web.backend.services import search_service

router = APIRouter(tags=['search'])

@router.get('/search', response_model=SearchResponse)
def search(q: str = Query(..., description='Search words (Boolean: AND, OR, NOT in capitals)'),
           k: int = Query(10, ge=1, le=50),
           method: Method = Query('hybrid_rerank', description='Ranking method'),
           engine=Depends(get_engine), plots=Depends(get_plots)):
    if not q.strip():
        raise HTTPException(400, 'Type a query.')
    try:
        return {'results': search_service.search_text(engine, plots, q, k, method)}
    except ValueError as e:  # bad Boolean syntax, e.g. "titanic AND"
        raise HTTPException(400, f'Boolean query: {e}')
