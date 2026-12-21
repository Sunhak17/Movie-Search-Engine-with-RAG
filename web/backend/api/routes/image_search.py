import io

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError

from web.backend.api.dependencies import get_engine, get_plots, require_image_index
from web.backend.schemas import Method, SearchResponse
from web.backend.services import search_service

router = APIRouter(tags=['image'], dependencies=[Depends(require_image_index)])

@router.post('/image', response_model=SearchResponse)
def search_by_photo(photo: UploadFile = File(...), q: str = Form(''), k: int = Form(10),
                    method: Method = Form('hybrid_rerank'),
                    engine=Depends(get_engine), plots=Depends(get_plots)):
    try:
        image = Image.open(io.BytesIO(photo.file.read()))
    except UnidentifiedImageError:
        raise HTTPException(400, 'That file is not an image we can read.')
    try:
        return {'results': search_service.search_photo(engine, plots, image, q, k, method)}
    except ValueError as e:  # bad Boolean syntax in the words
        raise HTTPException(400, f'Boolean query: {e}')

@router.get('/image-text', response_model=SearchResponse)
def search_posters_by_text(q: str = Query(..., description='Describe the poster'),
                           k: int = Query(10, ge=1, le=50),
                           engine=Depends(get_engine), plots=Depends(get_plots)):
    if not q.strip():
        raise HTTPException(400, 'Describe the poster.')
    return {'results': search_service.search_posters(engine, plots, q, k)}
