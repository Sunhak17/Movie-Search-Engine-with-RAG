// Shared fetch helpers for the FastAPI backend (web/backend/). Vite forwards the API paths to port 8000.

export async function handle<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.json().catch(() => ({}))
    const detail = typeof body.detail === 'string' ? body.detail : undefined
    throw new Error(detail ?? `Server error (${res.status})`)
  }
  return res.json() as Promise<T>
}

export const params = (p: Record<string, string | number>) =>
  new URLSearchParams(Object.entries(p).map(([key, value]) => [key, String(value)])).toString()
