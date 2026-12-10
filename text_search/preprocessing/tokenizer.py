import re

import nltk
from nltk.corpus import stopwords

try:
    STOP_WORDS = set(stopwords.words('english'))
except LookupError:
    nltk.download('stopwords', quiet=True)
    STOP_WORDS = set(stopwords.words('english'))

WORD = re.compile(r'[a-z0-9]+')


def tokenize(text):
    """Lowercase words and numbers, without stop words and single letters."""
    words = WORD.findall(str(text).lower())
    return [w for w in words if w not in STOP_WORDS and (len(w) > 1 or w.isdigit())]
