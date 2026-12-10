import hashlib

SYSTEM = 'You are a helpful assistant that answers questions about movies.'
INSTRUCTION = ("Answer the question in 2-3 sentences. Each passage starts with facts about a movie "
               "(title, release year, director, cast, genre) followed by part of its plot - use both. "
               "Base your answer only on the passages below. "
               "Only say 'I don't know' if none of the passages is about what the question asks.")
# Changes when the prompt changes, so cached answers from an older prompt are not reused
PROMPT_VERSION = hashlib.md5((SYSTEM + INSTRUCTION + 'facts-v1').encode()).hexdigest()[:8]


def build_messages(question, blocks):
    """Context blocks (document_processor.context_blocks) + question -> chat messages."""
    user = f"{INSTRUCTION}\n\nPassages:\n" + '\n\n'.join(blocks) + f'\n\nQuestion: {question}'
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}]
