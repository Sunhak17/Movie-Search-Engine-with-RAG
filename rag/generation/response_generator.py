from rag.generation.prompts import build_messages
from rag.ingestion.document_processor import context_blocks


def sources_of(passages):
    """One source per movie, in rank order."""
    return passages.drop_duplicates('movie_id')[['title', 'year', 'movie_id']].to_dict('records')


def generate_response(llm, details, question, passages, max_new_tokens=120):
    """LLM answer from the passages -> {'question', 'answer', 'sources', 'passages'}."""
    messages = build_messages(question, context_blocks(details, passages))
    return {
        'question': question,
        'answer': llm.generate(messages, max_new_tokens),
        'sources': sources_of(passages),
        'passages': passages,
    }
