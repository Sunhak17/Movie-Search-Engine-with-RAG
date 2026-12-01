import json
import os
import re
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np

from text_search.build_index import ROOT

DEFAULT_PATH = ROOT / 'data' / 'rag_cache.sqlite'
SIMILARITY = 0.92
COMPARE_TOP = 3


def normalize(question):
    return re.sub(r'\s+', ' ', re.sub(r'[^\w\s]', ' ', question.lower())).strip()


def numbers(question):
    return sorted(re.findall(r'\d+', question))


class AnswerCache:
    def __init__(self, path=None):
        self.path = Path(path or os.environ.get('RAG_CACHE') or DEFAULT_PATH)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.execute('''CREATE TABLE IF NOT EXISTS answers (
                id INTEGER PRIMARY KEY,
                question TEXT, norm TEXT, embedding BLOB, top_passages TEXT,
                answer TEXT, sources TEXT, passages TEXT,
                version TEXT, created TEXT, hits INTEGER DEFAULT 0)''')
            con.execute('CREATE INDEX IF NOT EXISTS idx_norm ON answers (norm, version)')

    def _connect(self):
        return sqlite3.connect(self.path)

    def _result(self, con, row, how):
        con.execute('UPDATE answers SET hits = hits + 1 WHERE id = ?', (row[0],))
        return {'question': row[1], 'answer': row[2], 'sources': json.loads(row[3]),
                'passages': json.loads(row[4]), 'cached': how}

    def exact(self, question, version):
        with self._connect() as con:
            row = con.execute('SELECT id, question, answer, sources, passages FROM answers '
                              'WHERE norm = ? AND version = ? ORDER BY id DESC LIMIT 1',
                              (normalize(question), version)).fetchone()
            return self._result(con, row, 'exact') if row else None

    def similar(self, question, vector, passage_ids, version):
        top = sorted(passage_ids[:COMPARE_TOP])
        nums = numbers(question)
        with self._connect() as con:
            rows = con.execute('SELECT id, question, answer, sources, passages, embedding, top_passages '
                               'FROM answers WHERE version = ?', (version,)).fetchall()
            best, best_score = None, SIMILARITY
            for row in rows:
                if json.loads(row[6]) != top or numbers(row[1]) != nums:
                    continue
                score = float(np.frombuffer(row[5], dtype=np.float32) @ vector)
                if score >= best_score:
                    best, best_score = row, score
            return self._result(con, best[:5], 'similar') if best else None

    def save(self, question, vector, result, version):
        passages = result['passages']
        with self._connect() as con:
            con.execute('INSERT INTO answers (question, norm, embedding, top_passages, answer, sources, passages, version, created) '
                        'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
                        (question, normalize(question), np.asarray(vector, dtype=np.float32).tobytes(),
                         json.dumps(sorted(passages['passage_id'].tolist()[:COMPARE_TOP])),
                         result['answer'], json.dumps(result['sources']),
                         passages.astype(object).where(passages.notna(), None).to_json(orient='records'),
                         version, datetime.now().isoformat(timespec='seconds')))

    def stats(self):
        with self._connect() as con:
            count, hits = con.execute('SELECT COUNT(*), COALESCE(SUM(hits), 0) FROM answers').fetchone()
        return {'answers': count, 'hits': hits, 'path': str(self.path)}
