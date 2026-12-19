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
    passages = to_movies(result['passages'], state.plots)
    wiki = state.engine.wiki_page
    sources = [{**s, 'wiki_page': wiki.get(s['movie_id'])} for s in result['sources']]
    for p in passages:
        p['wiki_page'] = wiki.get(p['movie_id'])
    return {
        'question': result['question'],
        'answer': result['answer'],
        'sources': sources,
        'passages': passages,
        'cached': result.get('cached'),
        'cached_from': result.get('cached_from'),
    }
