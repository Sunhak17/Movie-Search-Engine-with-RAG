export type Method = 'boolean' | 'tfidf' | 'bm25' | 'bm25_aliases' | 'embeddings' | 'hybrid' | 'hybrid_rerank'

export type MethodInfo = {
  value: Method
  label: string
  description: string
  group: 'Modern' | 'Classical'
  badge?: string
}

export const METHODS: MethodInfo[] = [
  { value: 'hybrid_rerank', label: 'Hybrid + re-ranker', description: 'Keywords + meaning, re-ranked by a model', group: 'Modern', badge: 'Best' },
  { value: 'hybrid', label: 'Hybrid', description: 'BM25 and embeddings combined (RRF)', group: 'Modern' },
  { value: 'embeddings', label: 'Embeddings', description: 'Finds plots by meaning, not exact words', group: 'Modern' },
  { value: 'bm25_aliases', label: 'BM25 + aliases', description: 'BM25 + other names + title/cast boost', group: 'Classical' },
  { value: 'bm25', label: 'BM25', description: 'Classic keyword ranking', group: 'Classical' },
  { value: 'tfidf', label: 'TF-IDF', description: 'Keyword weights with cosine similarity', group: 'Classical' },
  { value: 'boolean', label: 'Boolean', description: 'Exact rules: AND, OR, NOT in capitals', group: 'Classical', badge: 'Exact' },
]

export type Result = {
  rank: number
  movie_id: string
  title: string
  year: number
  score: number
  matched_by: string // "text" | "photo" | "text+photo" | "poster"
  passage_id: string | null // best passage of the movie (null for photo/poster-only results)
  text: string | null
  image_url: string | null
  wiki_page: string | null
  has_more: boolean // the full plot is longer than this passage
}

export type Source = {
  title: string
  year: number
  movie_id: string
  wiki_page: string | null
}

export type Answer = {
  question: string
  answer: string
  sources: Source[]
  passages: Result[]
  cached: 'exact' | 'similar' | null // answer reused from the answer cache
  cached_from: string | null // the earlier question it was saved for
}

export type Health = {
  search_ready: boolean
  image_search_ready: boolean
  rag_loaded: boolean
  rag_model: string
}
