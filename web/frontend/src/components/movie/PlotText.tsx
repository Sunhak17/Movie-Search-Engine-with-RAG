import { useState, type ReactNode } from 'react'
import { ChevronDown, ChevronUp, Loader2 } from 'lucide-react'
import { getPlot } from '../../services/movieService'

type Props = {
  movieId: string
  passage: string // the matched passage (shown first)
  render?: (text: string) => ReactNode // e.g. highlight the query words
  prefix?: ReactNode // e.g. "[1] Title (year):"
  clamp?: 3 | 6 // cut the passage at this many lines ("...") until "See more"
  hasMore?: boolean // false = the passage is already the whole plot, so no button
}

const CLAMP = { 3: 'line-clamp-3', 6: 'line-clamp-6' } // full class names so Tailwind generates them

/** A passage with "See more" (loads the movie's full plot) and "See less" (back to the passage). */
export default function PlotText({ movieId, passage, render = (t) => t, prefix, clamp, hasMore = true }: Props) {
  const [fullPlot, setFullPlot] = useState<string | null>(null)
  const [open, setOpen] = useState(false)
  const [loading, setLoading] = useState(false)

  async function toggle() {
    if (open) {
      setOpen(false)
      return
    }
    if (fullPlot === null) {
      setLoading(true)
      try {
        setFullPlot(await getPlot(movieId))
      } catch {
        setFullPlot(passage) // backend unavailable: keep the passage
      } finally {
        setLoading(false)
      }
    }
    setOpen(true)
  }

  const text = open && fullPlot ? fullPlot : passage

  return (
    <div>
      <p className={`text-sm leading-relaxed text-stone-700 ${clamp && hasMore && !open ? CLAMP[clamp] : ''}`}>
        {prefix}
        {prefix && ' '}
        {render(text)}
      </p>
      {hasMore && (
        <button
          type="button"
          onClick={toggle}
          disabled={loading}
          className="mt-1.5 flex items-center gap-1 text-sm font-medium text-emerald-700 hover:text-emerald-900 disabled:opacity-60"
        >
          {loading ? (
            <Loader2 className="h-4 w-4 animate-spin" />
          ) : open ? (
            <ChevronUp className="h-4 w-4" />
          ) : (
            <ChevronDown className="h-4 w-4" />
          )}
          {open ? 'See less' : 'See more'}
        </button>
      )}
    </div>
  )
}
