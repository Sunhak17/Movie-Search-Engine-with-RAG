// fetch() calls to the FastAPI backend (web/backend/). Vite forwards these paths to port 8000.
import type { Answer, Health, Result } from './types'

async function handle<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.json().catch(() => ({}))
    const detail = typeof body.detail === 'string' ? body.detail : undefined
    throw new Error(detail ?? `Server error (${res.status})`)
  }
  return res.json() as Promise<T>
}

const params = (p: Record<string, string | number>) =>
  new URLSearchParams(Object.entries(p).map(([key, value]) => [key, String(value)])).toString()

/** GET /health - what the backend has loaded */
export async function getHealth(): Promise<Health> {
  return handle<Health>(await fetch('/health'))
}

/** GET /search?q= - text, scene, character */
export async function search(q: string, k = 10): Promise<Result[]> {
  return (await handle<{ results: Result[] }>(await fetch(`/search?${params({ q, k })}`))).results
}

/** POST /image - photo upload; optional words are merged with the photo results */
export async function searchByPhoto(photo: File, q = '', k = 10): Promise<Result[]> {
  const form = new FormData()
  form.append('photo', photo)
  form.append('q', q)
  form.append('k', String(k))
  return (await handle<{ results: Result[] }>(await fetch('/image', { method: 'POST', body: form }))).results
}

/** GET /image-text?q= - posters that match a description */
export async function searchPostersByText(q: string, k = 10): Promise<Result[]> {
  return (await handle<{ results: Result[] }>(await fetch(`/image-text?${params({ q, k })}`))).results
}

/** GET /movie/{id} - the movie's full plot (for "See more") */
export async function getPlot(movieId: string): Promise<string> {
  return (await handle<{ plot: string }>(await fetch(`/movie/${encodeURIComponent(movieId)}`))).plot
}

/** GET /ask?q= - RAG answer + source movies */
export async function ask(q: string): Promise<Answer> {
  return handle<Answer>(await fetch(`/ask?${params({ q })}`))
}
