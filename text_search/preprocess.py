import re
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

try:
    STOP_WORDS = set(stopwords.words('english'))
except LookupError:
    nltk.download('stopwords', quiet=True)
    STOP_WORDS = set(stopwords.words('english'))

WORD = re.compile(r'[a-z0-9]+')
_stemmer = PorterStemmer()


@lru_cache(maxsize=300_000)
def stem(word):
    return _stemmer.stem(word)


def preprocess(text):
    words = WORD.findall(str(text).lower())
    return [stem(w) for w in words if w not in STOP_WORDS and (len(w) > 1 or w.isdigit())]
