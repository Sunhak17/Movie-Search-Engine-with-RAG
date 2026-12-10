import type { Answer } from '../types'
import { handle, params } from './http'

/** GET /ask?q= - RAG answer + source movies */
export async function ask(q: string): Promise<Answer> {
  return handle<Answer>(await fetch(`/ask?${params({ q })}`))
}
