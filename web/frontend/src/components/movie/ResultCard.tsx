import { useState, type ReactNode } from 'react'
import { ExternalLink, Film } from 'lucide-react'
import type { Result } from '../../types'
import PlotText from './PlotText'

const BADGE: Record<string, string> = {
  text: 'bg-emerald-100 text-emerald-800',
  photo: 'bg-teal-100 text-teal-800',
  poster: 'bg-lime-100 text-lime-800',
}

const STOP = new Set(['the', 'and', 'for', 'with', 'from', 'into', 'that', 'this', 'who', 'what', 'his', 'her'])

function highlight(text: string, query: string): ReactNode[] {
  const words = query
    .toLowerCase()
    .split(/\W+/)
    .filter((w) => w.length >= 3 && !STOP.has(w))
    .map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
  if (words.length === 0) return [text]
  const pattern = new RegExp(`\\b(${words.join('|')})\\w*`, 'gi')
  const parts: ReactNode[] = []
  let last = 0
  for (const match of text.matchAll(pattern)) {
    parts.push(text.slice(last, match.index))
    parts.push(
      <mark key={match.index} className="rounded bg-lime-200/80 px-0.5 text-stone-900">
        {match[0]}
      </mark>,
    )
    last = match.index + match[0].length
  }
  parts.push(text.slice(last))
  return parts
}

export default function ResultCard({ result, query }: { result: Result; query: string }) {
  const [imageFailed, setImageFailed] = useState(false)

  return (
    <article className="group flex gap-5 rounded-2xl border border-stone-200 bg-white p-4 shadow-sm transition hover:border-emerald-300 hover:shadow-md">
      <div className="h-40 w-28 shrink-0 overflow-hidden rounded-xl bg-emerald-50 shadow-md ring-1 ring-black/5">
        {result.image_url && !imageFailed ? (
          <img
            src={result.image_url}
            alt={`${result.title} poster`}
            loading="lazy"
            className="h-full w-full object-cover transition duration-300 group-hover:scale-105"
            onError={() => setImageFailed(true)}
          />
        ) : (
          <div className="flex h-full flex-col items-center justify-center gap-1 text-emerald-700/50">
            <Film className="h-8 w-8" />
            <span className="text-xs">No image</span>
          </div>
        )}
      </div>

      <div className="min-w-0 flex-1">
        <div className="flex items-start gap-3">
          <span className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-emerald-900 text-xs font-bold text-white">
            {result.rank}
          </span>
          <h3 className="text-lg leading-snug font-semibold text-stone-900 group-hover:text-emerald-800">
            {result.title} <span className="font-normal text-stone-500">({result.year})</span>
          </h3>
        </div>

        <div className="mt-2 flex flex-wrap items-center gap-2 text-xs">
          {result.matched_by.split('+').map((source) => (
            <span key={source} className={`rounded-full px-2.5 py-0.5 font-medium ${BADGE[source] ?? 'bg-stone-100 text-stone-700'}`}>
              {source}
            </span>
          ))}
          <span className="text-stone-400">score {result.score.toFixed(3)}</span>
          {result.wiki_page && (
            <a
              href={result.wiki_page}
              target="_blank"
              rel="noopener noreferrer"
              title="Source of this plot"
              className="flex items-center gap-1 text-emerald-700 hover:text-emerald-900 hover:underline"
            >
              Wikipedia <ExternalLink className="h-3 w-3" />
            </a>
          )}
        </div>

        {result.text && (
          <div className="mt-3">
            <PlotText movieId={result.movie_id} passage={result.text} render={(t) => highlight(t, query)} clamp={3} hasMore={result.has_more} />
          </div>
        )}
      </div>
    </article>
  )
}
