import type { Health, Method, Result } from '../types'
import { handle, params } from './http'

export async function search(q: string, method: Method = 'hybrid_rerank', k = 10): Promise<Result[]> {
  return (await handle<{ results: Result[] }>(await fetch(`/search?${params({ q, k, method })}`))).results
}

export async function getHealth(): Promise<Health> {
  return handle<Health>(await fetch('/health'))
}
