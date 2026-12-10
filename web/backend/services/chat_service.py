from web.backend.services.movie_service import to_movies


def get_rag(state):
    """Load the LLM on the first question only (~3 GB); the lock stops two requests loading it twice."""
    with state.rag_lock:
        if state.rag is None:
            from rag.rag_pipeline import RAG
            state.rag = RAG(state.engine)
    return state.rag


def ask(state, question):
    result = get_rag(state).answer(question)
    return {
        'question': result['question'],
        'answer': result['answer'],
        'sources': result['sources'],
        'passages': to_movies(result['passages'], state.plots),
        'cached': result.get('cached'),
        'cached_from': result.get('cached_from'),
    }
