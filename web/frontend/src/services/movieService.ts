import { handle } from './http'

export async function getPlot(movieId: string): Promise<string> {
  return (await handle<{ plot: string }>(await fetch(`/movie/${encodeURIComponent(movieId)}`))).plot
}
