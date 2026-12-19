"""Boolean retrieval over the inverted index: AND, OR, NOT and parentheses."""
# Examples:
#   titanic AND iceberg            both words
#   batman OR superman             either word
#   shark NOT jaws                 "shark" but not "jaws"
#   (batman OR superman) AND joker
#   tony stark                     no operator between words = AND
# Operators must be UPPERCASE: lowercase "and", "or", "not" are stop words, so normal searches ignore them.
# Precedence: NOT > AND > OR. Words go through the same preprocess() as the index (stop words, stemming).
import re

import numpy as np

TOKEN = re.compile(r'\(|\)|[^\s()]+')  # "(", ")" or a word
OPERATORS = {'AND', 'OR', 'NOT'}

# Grammar (recursive descent, one method per line):
#   expr     = and_expr (OR and_expr)*
#   and_expr = not_expr ([AND] not_expr)*
#   not_expr = NOT not_expr | "(" expr ")" | word
# Tree nodes: ('word', text), ('and', a, b), ('or', a, b), ('not', a)
class _Parser:
    def __init__(self, tokens):
        self.tokens, self.i = tokens, 0

    def peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def take(self):
        tok = self.peek()
        self.i += 1
        return tok

    def parse(self):
        if not self.tokens:
            raise ValueError('Empty query.')
        node = self.expr()
        if self.peek() is not None:
            raise ValueError(f"Unexpected '{self.peek()}'.")
        return node

    def expr(self):
        node = self.and_expr()
        while self.peek() == 'OR':
            self.take()
            node = ('or', node, self.and_expr())
        return node

    def and_expr(self):
        node = self.not_expr()
        while self.peek() not in (None, 'OR', ')'):
            if self.peek() == 'AND':
                self.take()
            node = ('and', node, self.not_expr())
        return node

    def not_expr(self):
        tok = self.take()
        if tok is None:
            raise ValueError('The query ends with an operator.')
        if tok == 'NOT':
            return ('not', self.not_expr())
        if tok == '(':
            node = self.expr()
            if self.take() != ')':
                raise ValueError("Missing ')'.")
            return node
        if tok in OPERATORS or tok == ')':
            raise ValueError(f"Unexpected '{tok}'.")
        return ('word', tok)

def parse(query):
    """Query string -> tree (ValueError with a readable message on bad syntax)."""
    return _Parser(TOKEN.findall(query)).parse()

def evaluate(node, postings, n_docs, preprocess):
    """Tree -> sorted array of matching passage rows, or None if the node sets no condition."""
    # None comes from a word that is only stop words (e.g. "the"): AND / OR skip it, NOT None stays None.
    kind = node[0]
    if kind == 'word':
        terms = preprocess(node[1])  # "spider-man" -> ['spider', 'man']: both must match
        if not terms:
            return None
        rows = None
        for t in terms:
            found = postings[t][0] if t in postings else np.array([], dtype=np.int32)
            rows = found if rows is None else np.intersect1d(rows, found, assume_unique=True)
        return rows
    if kind == 'not':
        inner = evaluate(node[1], postings, n_docs, preprocess)
        return None if inner is None else np.setdiff1d(np.arange(n_docs), inner, assume_unique=True)
    a = evaluate(node[1], postings, n_docs, preprocess)
    b = evaluate(node[2], postings, n_docs, preprocess)
    if a is None or b is None:
        return b if a is None else a
    if kind == 'and':
        return np.intersect1d(a, b, assume_unique=True)  # in both
    return np.union1d(a, b)  # in either

def positive_terms(node, preprocess, negated=False):
    """Index terms that are not under a NOT (used to rank the matches)."""
    kind = node[0]
    if kind == 'word':
        return [] if negated else preprocess(node[1])
    if kind == 'not':
        return positive_terms(node[1], preprocess, not negated)
    return positive_terms(node[1], preprocess, negated) + positive_terms(node[2], preprocess, negated)

def boolean_search(query, postings, n_docs, preprocess):
    """Query -> (sorted matching rows, terms to rank them by)."""
    tree = parse(query)
    rows = evaluate(tree, postings, n_docs, preprocess)
    if rows is None:
        rows = np.array([], dtype=np.int64)
    return rows, positive_terms(tree, preprocess)
