import io

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from PIL import Image, UnidentifiedImageError

from ..schemas import SearchResponse, to_movies

router = APIRouter(tags=['image'])


def require_image_index(request: Request):
    if not request.app.state.image_index.exists():
        raise HTTPException(400, 'Photo search is not available yet: the image index has not been built.')


@router.post('/image', response_model=SearchResponse)
def search_by_photo(request: Request, photo: UploadFile = File(...), q: str = Form(''), k: int = Form(10)):
    require_image_index(request)
    try:
        image = Image.open(io.BytesIO(photo.file.read()))
    except UnidentifiedImageError:
        raise HTTPException(400, 'That file is not an image we can read.')
    results = request.app.state.engine.search(q, image=image, k=max(1, min(k, 50)))
    return {'results': to_movies(results, request.app.state.plots)}


@router.get('/image-text', response_model=SearchResponse)
def search_posters_by_text(request: Request, q: str = Query(..., description='Describe the poster'),
                           k: int = Query(10, ge=1, le=50)):
    require_image_index(request)
    if not q.strip():
        raise HTTPException(400, 'Describe the poster.')
    results = request.app.state.engine.search_posters_by_text(q, k=k)
    return {'results': to_movies(results, request.app.state.plots)}
