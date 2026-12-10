import { handle } from './http'

/** GET /movie/{id} - the movie's full plot (for "See more") */
export async function getPlot(movieId: string): Promise<string> {
  return (await handle<{ plot: string }>(await fetch(`/movie/${encodeURIComponent(movieId)}`))).plot
}
