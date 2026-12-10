import type { Result } from '../types'
import { handle, params } from './http'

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
