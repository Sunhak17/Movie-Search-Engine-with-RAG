import type { Health, Result } from '../types'
import { handle, params } from './http'

/** GET /search?q= - text, scene, character */
export async function search(q: string, k = 10): Promise<Result[]> {
  return (await handle<{ results: Result[] }>(await fetch(`/search?${params({ q, k })}`))).results
}

/** GET /health - what the backend has loaded */
export async function getHealth(): Promise<Health> {
  return handle<Health>(await fetch('/health'))
}
