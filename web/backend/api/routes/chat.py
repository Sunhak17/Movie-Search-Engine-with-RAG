from fastapi import APIRouter, Depends, HTTPException, Query

from web.backend.api.dependencies import get_state
from web.backend.schemas import AskResponse
from web.backend.services import chat_service

router = APIRouter(tags=['ask'])


@router.get('/ask', response_model=AskResponse)
def ask(q: str = Query(..., description='A question about a movie'), state=Depends(get_state)):
    if not q.strip():
        raise HTTPException(400, 'Type a question.')
    return chat_service.ask(state, q)
