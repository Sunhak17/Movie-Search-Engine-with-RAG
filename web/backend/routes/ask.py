from fastapi import APIRouter, HTTPException, Query, Request

from ..schemas import AskResponse, to_movies

router = APIRouter(tags=['ask'])


def get_rag(state):
    with state.rag_lock:
        if state.rag is None:
            from rag.answer import RAG
            state.rag = RAG(state.engine)
    return state.rag


@router.get('/ask', response_model=AskResponse)
def ask(request: Request, q: str = Query(..., description='A question about a movie')):
    if not q.strip():
        raise HTTPException(400, 'Type a question.')
    result = get_rag(request.app.state).answer(q)
    return {
        'question': result['question'],
        'answer': result['answer'],
        'sources': result['sources'],
        'passages': to_movies(result['passages'], request.app.state.plots),
        'cached': result.get('cached'),
        'cached_from': result.get('cached_from'),
    }
