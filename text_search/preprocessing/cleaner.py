import re

CITATION = re.compile(r'\[\d+\]')
SPACES = re.compile(r'\s+')


def clean_text(text):
    """Remove Wikipedia citation marks like [1] and collapse whitespace/newlines."""
    return SPACES.sub(' ', CITATION.sub('', str(text))).strip()
