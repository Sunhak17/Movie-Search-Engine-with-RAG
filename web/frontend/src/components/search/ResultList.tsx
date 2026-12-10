import { SearchX } from 'lucide-react'
import type { Result } from '../../types'
import ResultCard from '../movie/ResultCard'

type Props = {
  results: Result[]
  query: string // used to highlight words in the passages
  seconds: number | null
}

/** The list of result cards. */
export default function ResultList({ results, query, seconds }: Props) {
  if (results.length === 0) {
    return (
      <div className="flex flex-col items-center gap-2 rounded-2xl border border-dashed border-stone-300 bg-white py-12 text-stone-500">
        <SearchX className="h-8 w-8 text-emerald-700/50" />
        <p>No results. Try different words.</p>
      </div>
    )
  }
  return (
    <div>
      <p className="mb-4 text-sm text-stone-500">
        <span className="font-semibold text-emerald-900">{results.length} movies</span>
        {seconds !== null && ` · ${seconds.toFixed(1)} s`}
      </p>
      <div className="flex flex-col gap-4">
        {results.map((r) => (
          <ResultCard key={r.movie_id} result={r} query={query} />
        ))}
      </div>
    </div>
  )
}
