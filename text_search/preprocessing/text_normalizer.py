from functools import lru_cache

from nltk.stem import PorterStemmer

from text_search.preprocessing.tokenizer import tokenize

_stemmer = PorterStemmer()

@lru_cache(maxsize=300_000)
def stem(word):
    return _stemmer.stem(word)

def preprocess(text):
    return [stem(w) for w in tokenize(text)]
