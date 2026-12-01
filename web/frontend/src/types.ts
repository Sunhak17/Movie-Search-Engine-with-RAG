// Same fields as web/backend/schemas.py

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
  has_more: boolean // the full plot is longer than this passage
}

export type Source = {
  title: string
  year: number
  movie_id: string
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
