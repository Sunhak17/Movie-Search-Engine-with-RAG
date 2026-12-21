import re

CITATION = re.compile(r'\[\d+\]')
SPACES = re.compile(r'\s+')

def clean_text(text):
    return SPACES.sub(' ', CITATION.sub('', str(text))).strip()
