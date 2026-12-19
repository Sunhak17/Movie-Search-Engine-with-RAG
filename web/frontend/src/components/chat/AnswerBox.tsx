import { useEffect, useState } from 'react'
import { BookOpen, ExternalLink, Film, Loader2, Sparkles } from 'lucide-react'
import Markdown from 'react-markdown'
import type { Answer } from '../../types'
import PlotText from '../movie/PlotText'

type Props = {
  answer: Answer | null
  loading: boolean
  modelLoaded: boolean // false = the first question also loads the language model
}

function PassagePoster({ url, title }: { url: string | null; title: string }) {
  const [failed, setFailed] = useState(false)
  return (
    <div className="float-left mr-4 mb-2 h-36 w-24 overflow-hidden rounded-xl bg-emerald-50 shadow-md ring-1 ring-black/5">
      {url && !failed ? (
        <img src={url} alt={`${title} poster`} loading="lazy" className="h-full w-full object-cover" onError={() => setFailed(true)} />
      ) : (
        <div className="flex h-full items-center justify-center text-emerald-700/40">
          <Film className="h-7 w-7" />
        </div>
      )}
    </div>
  )
}

export default function AnswerBox({ answer, loading, modelLoaded }: Props) {
  const [elapsed, setElapsed] = useState(0)

  // Count seconds while waiting - answers can take a while on a CPU
  useEffect(() => {
    if (!loading) return
    setElapsed(0)
    const timer = setInterval(() => setElapsed((s) => s + 1), 1000)
    return () => clearInterval(timer)
  }, [loading])

  if (loading) {
    return (
      <div className="rounded-2xl border border-l-4 border-emerald-200 border-l-emerald-600 bg-white p-6 shadow-sm" aria-busy="true">
        <div className="flex items-center justify-between gap-3">
          <p className="flex items-center gap-2 text-sm font-semibold tracking-wide text-emerald-800 uppercase">
            <Sparkles className="h-4 w-4" /> Answer
          </p>
          <span className="flex items-center gap-1.5 text-xs text-stone-400">
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
            {modelLoaded ? `${elapsed} s` : `Loading the language model… ${elapsed} s`}
          </span>
        </div>

        <div className="mt-4 animate-pulse space-y-3">
          <div className="h-4 w-full rounded-full bg-emerald-100" />
          <div className="h-4 w-11/12 rounded-full bg-emerald-100" />
          <div className="h-4 w-3/5 rounded-full bg-emerald-100" />
        </div>

        <div className="mt-6 flex animate-pulse flex-wrap items-center gap-2">
          <div className="h-4 w-14 rounded-full bg-stone-100" />
          <div className="h-7 w-32 rounded-full bg-emerald-50 ring-1 ring-emerald-100" />
          <div className="h-7 w-24 rounded-full bg-emerald-50 ring-1 ring-emerald-100" />
          <div className="h-7 w-36 rounded-full bg-emerald-50 ring-1 ring-emerald-100" />
        </div>
      </div>
    )
  }
  if (!answer) return null

  return (
    <>
    <div className="rounded-2xl border border-l-4 border-emerald-200 border-l-emerald-600 bg-white p-6 shadow-sm">
      <p className="flex items-center gap-2 text-sm font-semibold tracking-wide text-emerald-800 uppercase">
        <Sparkles className="h-4 w-4" /> Answer
      </p>
      <div className="mt-2 space-y-2 text-lg leading-relaxed text-stone-900 [&_li]:mt-1 [&_ol]:list-decimal [&_ol]:pl-6 [&_strong]:font-semibold [&_ul]:list-disc [&_ul]:pl-6">
        <Markdown>{answer.answer}</Markdown>
      </div>

      <div className="mt-5 flex flex-wrap items-center gap-2">
        <span className="text-sm text-stone-500">Sources:</span>
        {answer.sources.map((s) =>
          s.wiki_page ? (
            <a
              key={s.movie_id}
              href={s.wiki_page}
              target="_blank"
              rel="noopener noreferrer"
              title="Open the Wikipedia page"
              className="flex items-center gap-1 rounded-full bg-emerald-50 px-3 py-1 text-sm text-emerald-900 ring-1 ring-emerald-200 hover:bg-emerald-100"
            >
              {s.title} ({s.year}) <ExternalLink className="h-3 w-3" />
            </a>
          ) : (
            <span key={s.movie_id} className="rounded-full bg-emerald-50 px-3 py-1 text-sm text-emerald-900 ring-1 ring-emerald-200">
              {s.title} ({s.year})
            </span>
          ),
        )}
      </div>
      <p className="mt-4 text-xs text-stone-400">Answers use only the passages below from the movie plots.</p>
    </div>

    <details className="group">
        <summary className="flex cursor-pointer items-center gap-2 text-sm font-medium text-emerald-700 hover:text-emerald-900">
          <BookOpen className="h-4 w-4" />
          Show the {answer.passages.length} passages the answer is based on
        </summary>
        <ol className="mt-4 grid items-start gap-4 md:grid-cols-2">
          {answer.passages.map((p, i) => (
            <li key={p.passage_id ?? i} className="flow-root rounded-2xl border border-stone-200 bg-white p-4 shadow-sm">
              {/* the poster floats left, so the text wraps under it once it is past the poster */}
              <PassagePoster url={p.image_url} title={p.title} />
              <PlotText
                movieId={p.movie_id}
                passage={p.text ?? ''}
                hasMore={p.has_more}
                clamp={6}
                prefix={
                  <span className="font-semibold text-emerald-900">
                    [{i + 1}] {p.title} ({p.year}):
                  </span>
                }
              />
              {p.wiki_page && (
                <a
                  href={p.wiki_page}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="mt-2 inline-flex items-center gap-1 text-xs text-emerald-700 hover:text-emerald-900 hover:underline"
                >
                  Wikipedia <ExternalLink className="h-3 w-3" />
                </a>
              )}
            </li>
          ))}
        </ol>
    </details>
    </>
  )
}
