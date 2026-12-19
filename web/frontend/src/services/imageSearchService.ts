import type { Method, Result } from '../types'
import { handle, params } from './http'

export async function searchByPhoto(photo: File, q = '', method: Method = 'hybrid_rerank', k = 10): Promise<Result[]> {
  const form = new FormData()
  form.append('photo', photo)
  form.append('q', q)
  form.append('k', String(k))
  form.append('method', method)
  return (await handle<{ results: Result[] }>(await fetch('/image', { method: 'POST', body: form }))).results
}

export async function searchPostersByText(q: string, k = 10): Promise<Result[]> {
  return (await handle<{ results: Result[] }>(await fetch(`/image-text?${params({ q, k })}`))).results
}
